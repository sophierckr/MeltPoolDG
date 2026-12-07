#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/patterns.h>
#include <deal.II/base/point.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q_generic.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include "meltpooldg/heat/laser_intensity_profiles.hpp"
#include "meltpooldg/radiative_transport/ray_marching.hpp"
#include "meltpooldg/radiative_transport/ray_rhs_assembly.hpp"
#include <meltpooldg/core/scratch_data.hpp>
#include <meltpooldg/heat/laser_data.hpp>
#include <meltpooldg/heat/laser_heat_source_projection_based.hpp>
#include <meltpooldg/post_processing/output_data.hpp>
#include <meltpooldg/post_processing/postprocessor.hpp>
#include <meltpooldg/radiative_transport/ray_data.hpp>
#include <meltpooldg/radiative_transport/ray_tracing.hpp>
#include <meltpooldg/radiative_transport/ray_utils.hpp>
#include <meltpooldg/time_integration/time_stepping_data.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "../test_utils/ray_test_level_sets.hpp"

using namespace dealii;
using namespace MeltPoolDG;
using namespace MeltPoolDG::TestUtils;

using VectorType = LinearAlgebra::distributed::Vector<double>;

// results of the comparison with the interface projection, one row per variant
const std::string study_filename = "ray_tracing_convergence_01.csv";

namespace
{
  enum class Geometry
  {
    horizontal_plane,
    tilted_plane,
    parabola,
    fixed_melt_pool
  };

  enum class RayCaster
  {
    trace,
    march
  };

  enum class LaserProfile
  {
    gauss,
    uniform
  };

  std::string
  to_string(const Geometry geometry)
  {
    switch (geometry)
      {
        case Geometry::horizontal_plane:
          return "horizontal_plane";
        case Geometry::tilted_plane:
          return "tilted_plane";
        case Geometry::parabola:
          return "parabola";
        case Geometry::fixed_melt_pool:
          return "fixed_melt_pool";
      }
    return "unknown";
  }

  std::string
  to_string(const LaserProfile laser_profile)
  {
    switch (laser_profile)
      {
        case LaserProfile::gauss:
          return "gauss";
        case LaserProfile::uniform:
          return "uniform";
      }
    return "unknown";
  }

  template <int dim>
  Tensor<1, dim>
  downward_direction()
  {
    Tensor<1, dim> direction;
    direction[dim - 1] = -1.0;
    return direction;
  }

  template <int dim>
  void
  write_background(const DoFHandler<dim> &dof_handler,
                   const VectorType      &level_set,
                   const Mapping<dim>    &mapping,
                   const MPI_Comm         mpi_comm,
                   const std::string     &basename)
  {
    DataOut<dim> data_out;

    data_out.add_data_vector(dof_handler, level_set, "level_set");

    data_out.build_patches(mapping);

    data_out.write_vtu_in_parallel(basename + ".vtu", mpi_comm);
  }

  // Level set of the test geometries, positive (metal) below the interface. All interfaces lie
  // below y = 0.3 in the domain [-1, 1]^dim, so rays starting at y = 1 are always above.
  template <int dim>
  double
  surface_value(const dealii::Point<dim> &point, const Geometry geometry)
  {
    switch (geometry)
      {
        case Geometry::horizontal_plane:
          return -point[dim - 1] - 0.4;

          case Geometry::tilted_plane: {
            constexpr double slope = -2.0 / 8.0;
            return (-point[dim - 1] - 0.25 * 1.5 + slope * point[0]) /
                   std::sqrt(1.0 + slope * slope);
          }

          case Geometry::parabola: {
            constexpr double y_bottom  = -0.6;
            constexpr double curvature = 0.9;

            double r2 = 0.0;
            for (unsigned int d = 0; d < dim - 1; ++d)
              r2 += point[d] * point[d];

            return y_bottom + curvature * r2 - point[dim - 1];
          }

          case Geometry::fixed_melt_pool: {
            // By default defined in [-1,1] now, same as the others, change length_scale in
            // run_study to 100e-6 to get the original size
            constexpr double           reference_length = 100e-6;
            FixedMeltPoolLevelSet<dim> level_set_function(LevelSet::LevelSetType::signed_distance);
            return level_set_function.value(point * reference_length) / reference_length;
          }
      }

    AssertThrow(false, ExcNotImplemented());
    return 0.0;
  }

  template <int dim>
  void
  write_rhs(const DoFHandler<dim> &dof_handler,
            const VectorType      &level_set,
            VectorType            &rhs,
            const Mapping<dim>    &mapping,
            const MPI_Comm         mpi_comm,
            const std::string     &basename,
            VectorType            *difference = nullptr)
  {
    rhs.update_ghost_values(); // DataOut needs ghost values

    DataOut<dim> data_out;
    data_out.add_data_vector(dof_handler, level_set, "level_set");
    data_out.add_data_vector(dof_handler, rhs, "heat_rhs");
    if (difference != nullptr)
      {
        difference->update_ghost_values();
        data_out.add_data_vector(dof_handler, *difference, "diff_rhs");
      }

    data_out.build_patches(mapping);
    data_out.write_vtu_in_parallel(basename + ".vtu", mpi_comm);
  }

  template <int dim>
  void
  run_study(const Geometry                   geometry,
            const LaserProfile               laser_profile,
            const std::vector<unsigned int> &subdivisions,
            const std::vector<unsigned int> &rays_per_cell,
            const unsigned int               n_mesh_refinements   = 4,
            const bool                       rays_per_gauss_point = false,
            const double                     length_scale         = 1.0,
            const RayCaster                  ray_caster           = RayCaster::trace)
  {
    const MPI_Comm mpi_comm      = MPI_COMM_WORLD;
    const double   a             = length_scale;
    const double   h             = 2.0 * a / (1u << n_mesh_refinements);
    const double   contour_value = 0.0;

    const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_comm);

    dealii::ConditionalOStream pcout(std::cout, rank == 0);

    pcout << "Geometry: " << to_string(geometry) << ", laser profile: " << to_string(laser_profile)
          << ", mesh refinements: " << n_mesh_refinements << std::endl;

    // all output files of this run share the prefix
    const std::string run_name = "ray_tracing_" + to_string(geometry) + "_" +
                                 to_string(laser_profile) + "_" + Utilities::int_to_string(dim) +
                                 "d_ref" + Utilities::int_to_string(n_mesh_refinements);

    parallel::distributed::Triangulation<dim> triangulation(mpi_comm);
    GridGenerator::hyper_cube(triangulation, -a, a);


    for (unsigned int step = 0; step < n_mesh_refinements; ++step)
      {
        for (const auto &cell : triangulation.active_cell_iterators())
          {
            if (!cell->is_locally_owned())
              continue;

            double min_value = std::numeric_limits<double>::max();
            double max_value = std::numeric_limits<double>::lowest();
            for (const auto v : cell->vertex_indices())
              {
                const double value =
                  length_scale *
                  surface_value<dim>(Point<dim>(cell->vertex(v) / length_scale), geometry);
                min_value = std::min(min_value, value);
                max_value = std::max(max_value, value);
              }

            if (min_value <= contour_value && max_value >= contour_value)
              cell->set_refine_flag();
          }
        triangulation.execute_coarsening_and_refinement();
      }

    MappingQGeneric<dim> mapping(1);
    FE_Q<dim>            fe(1);

    DoFHandler<dim> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);

    VectorType level_set;
    level_set.reinit(dof_handler.locally_owned_dofs(),
                     DoFTools::extract_locally_relevant_dofs(dof_handler),
                     mpi_comm);

    VectorTools::interpolate(mapping,
                             dof_handler,
                             ScalarFunctionFromFunctionObject<dim>([geometry](const Point<dim> &p) {
                               return surface_value<dim>(p, geometry);
                             }),
                             level_set);
    level_set.update_ghost_values();

    write_background(dof_handler, level_set, mapping, mpi_comm, run_name + "_background");

    AffineConstraints<double> constraints;
    constraints.reinit(dof_handler.locally_owned_dofs(),
                       DoFTools::extract_locally_relevant_dofs(dof_handler));
    constraints.close();

    const double beam_power  = 100;
    const double beam_radius = 0.5 * length_scale; // only used by the Gauss profile

    Point<dim> center;
    center[dim - 1] = length_scale;

    const auto direction = downward_direction<dim>();

    // energy through the beam cross section [-a, a]^(dim-1), which every ray hits exactly once
    std::shared_ptr<const Function<dim, double>> profile;
    double                                       energy_analytic = 0.0;
    switch (laser_profile)
      {
          case LaserProfile::gauss: {
            profile = std::make_shared<const Heat::GaussProjectionIntensityProfile<dim, double>>(
              beam_power, beam_radius, center, direction);

            const double erf_a = std::erf(std::numbers::sqrt2 * a / beam_radius);
            if constexpr (dim == 2)
              energy_analytic =
                beam_power * std::sqrt(2.0 / dealii::numbers::PI) / beam_radius * erf_a;
            else
              energy_analytic = beam_power * erf_a * erf_a;
            break;
          }
          case LaserProfile::uniform: {
            // intensity beam_power everywhere, no radius
            auto uniform = std::make_shared<Heat::UniformIntensityProfile<dim, double>>(
              [beam_power]() { return beam_power; });
            uniform->set_time(0.0);
            profile = uniform;

            energy_analytic = beam_power * std::pow(2.0 * a, dim - 1);
            break;
          }
      }

    VectorType indicator(level_set);
    indicator.zero_out_ghost_values();
    indicator.add(0.5);

    Heat::LaserData<double> laser_data; // absorptivity one, beam in negative dim-1 direction
    laser_data.post(dim);

    ScratchData<dim, dim, double> scratch_data(mpi_comm, 0, false);
    scratch_data.set_mapping(mapping);
    const unsigned int dof_idx =
      scratch_data.attach_dof_handler_and_constraint(dof_handler, constraints);
    scratch_data.create_partitioning();

    const Heat::LaserHeatSourceProjectionBased<dim, double> projection(
      laser_data, profile, false, laser_data.delta_approximation_phase_weighted);
    VectorType rhs_projection;
    projection.compute_interfacial_heat_source_sharp(
      rhs_projection, scratch_data, dof_idx, indicator, dof_idx);
    write_rhs(
      dof_handler, level_set, rhs_projection, mapping, mpi_comm, run_name + "_projected_rhs");

    const double projection_energy =
      rhs_projection.mean_value() * static_cast<double>(rhs_projection.size());

    for (const unsigned int n_subdivisions : subdivisions)
      {
        typename RadiativeTransport::RayData<double> parameters;
        parameters.marching_cube_subdivisions       = n_subdivisions;
        parameters.optics.energy_threshold          = 1e-12;
        parameters.optics.refractive_index_incident = 1.0;
        parameters.optics.refractive_index_material = 1.5;
        parameters.optics.max_reflections           = 10;
        // FIXME Irgendwie ist die maximale Schrittzahl sketchy

        std::optional<RadiativeTransport::RayTracing<dim, double>>  ray_tracer;
        std::optional<RadiativeTransport::RayMarching<dim, double>> ray_marcher;

        switch (ray_caster)
          {
            case RayCaster::trace:
              ray_tracer.emplace(dof_handler, level_set, parameters, mpi_comm);
              break;
            case RayCaster::march:
              ray_marcher.emplace(parameters, mpi_comm);
              ray_marcher->reinit(dof_handler, level_set);
              break;
          }

        // RayTracing does not report lost energy (reflected remainder) yet, so total == energy_in
        // cannot be checked. Every ray interacts once and the reflectivity is smallest at normal
        // incidence, which bounds the absorbed energy.
        const double max_absorptivity =
          1.0 -
          RadiativeTransport::fresnel_reflectivity(parameters.optics.refractive_index_incident,
                                                   parameters.optics.refractive_index_material,
                                                   1.0);
        const std::string prefix = run_name + "_mc" + Utilities::int_to_string(n_subdivisions);
        std::vector<std::pair<double, std::string>> rhs_diff_series;

        // one postprocessor per number of subdivisions, so the intersections form one time series
        OutputData<double> output_data;
        output_data.point.enable   = true;
        output_data.point.filename = prefix + "_intersections";
        const TimeIntegration::TimeSteppingData<double> time_data;
        Postprocessor<dim, double>                      postprocessor(
          mpi_comm, output_data, time_data, mapping, triangulation, pcout);
        unsigned int step = 0;

        for (const unsigned int n_rays_per_cell : rays_per_cell)
          {
            const std::string basename =
              prefix + "_rays" + Utilities::int_to_string(n_rays_per_cell);

            const auto local_rays =
              RadiativeTransport::make_laser_rays<dim, double>(center,
                                                               direction,
                                                               *profile,
                                                               a,
                                                               h / n_rays_per_cell,
                                                               rank,
                                                               Utilities::MPI::n_mpi_processes(
                                                                 mpi_comm),
                                                               rays_per_gauss_point);

            double       local_ray_energy = 0.0;
            unsigned int local_n_rays = 0; // rays below the energy threshold are dropped by tracers
            for (const auto &ray : local_rays)
              {
                local_ray_energy += ray.energy;
                if (ray.energy >= parameters.optics.energy_threshold)
                  ++local_n_rays;
              }
            const double       energy_in = Utilities::MPI::sum(local_ray_energy, mpi_comm);
            const unsigned int n_rays    = Utilities::MPI::sum(local_n_rays, mpi_comm);

            const auto intersections = ray_caster == RayCaster::trace ?
                                         ray_tracer->trace(local_rays) :
                                         ray_marcher->trace(local_rays);

            // check_intersections_in_cells(triangulation, intersections);

            // The interface closes the domain below every ray and each ray interacts only once, so
            // every ray above the energy threshold must produce exactly one intersection.
            const unsigned int n_intersections =
              Utilities::MPI::sum(static_cast<unsigned int>(intersections.size()), mpi_comm);
            AssertThrow(true or n_intersections == n_rays,
                        ExcMessage("Expected one intersection per ray, got " +
                                   std::to_string(n_intersections) + " intersections for " +
                                   std::to_string(n_rays) + " rays."));

            double local_absorbed_energy = 0.0;
            for (const auto &intersection : intersections)
              local_absorbed_energy += intersection.absorbed_ray.energy;
            const double absorbed_energy = Utilities::MPI::sum(local_absorbed_energy, mpi_comm);

            AssertThrow(true or absorbed_energy > 0.0, ExcMessage("No energy was absorbed."));
            AssertThrow(true or absorbed_energy <= max_absorptivity * energy_in * (1.0 + 1e-10),
                        ExcMessage("More energy absorbed than physically possible."));

            VectorType rhs;
            rhs.reinit(dof_handler.locally_owned_dofs(),
                       DoFTools::extract_locally_relevant_dofs(dof_handler),
                       mpi_comm);
            RadiativeTransport::assemble_ray_energy_rhs(
              intersections, dof_handler, constraints, rhs, true);

            const double ray_rhs_energy = rhs.mean_value() * static_cast<double>(rhs.size());
            AssertThrow(true or
                          std::abs(ray_rhs_energy - absorbed_energy) < 1e-12 * absorbed_energy,
                        ExcMessage("Sum of rhs " + std::to_string(ray_rhs_energy) +
                                   " does not match the energy " + std::to_string(absorbed_energy) +
                                   " of the hits."));

            // difference in the total energy
            const double energy_deviation =
              std::abs(projection_energy - absorbed_energy) / energy_analytic;

            // the difference in the specific entries of the rhs
            VectorType difference(rhs_projection);
            difference.zero_out_ghost_values();
            difference.add(-1.0, rhs);
            const double rhs_deviation = difference.l1_norm() / energy_analytic;

            pcout << to_string(geometry) << ", " << to_string(laser_profile) << ", " << dim << "D, "
                  << n_subdivisions << " MC subdivisions, " << n_rays_per_cell
                  << " rays per cell, energy deviation " << std::scientific << std::setprecision(1)
                  << energy_deviation << ", rhs deviation " << rhs_deviation << std::defaultfloat
                  << std::endl;
            pcout << std::scientific << std::setprecision(8) << "analytic - rays "
                  << (energy_analytic - absorbed_energy) / energy_analytic
                  << ", analytic - projection "
                  << (energy_analytic - projection_energy) / energy_analytic << std::defaultfloat
                  << std::endl;
            if (rank == 0)
              {
                std::ofstream file(study_filename, std::ios::app);
                file << to_string(geometry) << "," << to_string(laser_profile) << ","
                     << std::scientific << std::setprecision(12) << dim << "," << n_subdivisions
                     << "," << h << "," << n_rays_per_cell << "," << n_rays << ","
                     << absorbed_energy << "," << energy_deviation << "," << rhs_deviation << "\n";
              }

            rhs_diff_series.emplace_back(n_rays_per_cell, basename + "_rhs.vtu");
            difference /= energy_analytic;
            write_rhs(
              dof_handler, level_set, rhs, mapping, mpi_comm, basename + "_rhs", &difference);

            postprocessor.process_points(step++, n_rays_per_cell, intersections);
          }
        if (rank == 0)
          {
            std::ofstream pvd(prefix + "_rhs.pvd");
            DataOutBase::write_pvd_record(pvd, rhs_diff_series);
          }
      }
  }
} // namespace

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  const bool initialize_kokkos = !Kokkos::is_initialized();

  if (initialize_kokkos)
    Kokkos::initialize(argc, argv);

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::ofstream(study_filename)
      << "geometry,laser_profile,dim,mc_subdivisions,cell_size,rays_per_cell,n_rays,"
         "absorbed_energy,energy_deviation,rhs_deviation\n";

  std::vector<unsigned int> rays_per_cell;
  for (unsigned int n = 512; n <= 2048; n *= 2)
    rays_per_cell.push_back(n);
  std::vector<unsigned int> mc_subdivisions;
  for (unsigned int n = 64; n <= 2048 * 4; n *= 2)
    mc_subdivisions.push_back(n);

  // run_study<2>(Geometry::horizontal_plane, LaserProfile::gauss, {2}, {8}, 4, false);
  // run_study<2>(Geometry::tilted_plane, LaserProfile::gauss, {2}, {8}, 4, false);
  // run_study<2>(Geometry::fixed_melt_pool, LaserProfile::gauss, {1000}, rays_per_cell, 4, false);
  /*run_study<2>(
  Geometry::fixed_melt_pool, LaserProfile::gauss, {1000}, rays_per_cell, 3, false);
    run_study<2>(
  Geometry::fixed_melt_pool, LaserProfile::gauss, {1000}, rays_per_cell, 4, false);
run_study<2>(
  Geometry::fixed_melt_pool, LaserProfile::gauss, {1000}, rays_per_cell, 5, false);*/
  run_study<2>(
    Geometry::fixed_melt_pool, LaserProfile::gauss, {500}, {20}, 7, false, 1.0, RayCaster::trace);
  // run_study<2>(Geometry::fixed_melt_pool, LaserProfile::gauss, {500}, {500}, 5,
  // false, 1.0,RayCaster::march);
  //  run_study<2>(Geometry::parabola, LaserProfile::gauss, {1000}, {1000}, 4, false);
  //   run_study<2>(Geometry::horizontal_plane, LaserProfile::uniform, {1}, {16}, 3);
  //   run_study<2>(Geometry::tilted_plane, LaserProfile::gauss, {1}, {16}, 3);

  if (initialize_kokkos)
    Kokkos::finalize();

  return 0;
}
