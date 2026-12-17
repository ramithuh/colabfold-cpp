// --defaults: the run settings each model's own package folds with, read from each source - where a command sets
// neither, cf-af3 takes these. The recycles are this port's count (passes after the first) except chai-1's, which
// are its passes (recycleFromInit), as chai-lab counts them:
//   alphafold3  run_alphafold.py                    10 recycles (11 passes), 5 samples, 200 steps
//   boltz2      Boltz 2.2.1, `boltz predict`        3 recycling steps (4 passes), 1 sample, 200 steps
//   chai1       chai-lab 0.6.1, run_inference        3 trunk recycles (3 passes), 5 samples, 200 steps, its second-order
//               sampler (DiffusionConfig.second_order: two denoiser calls a step)
//   protenix2   Protenix, configs_model_type.py's "protenix-v2" and configs_base.py: N_cycle 10 (10 passes:
//               --recycles=9 here), N_sample 5, N_step 200
//   opendde     OpenDDE 1.1.0, model_base.py and inference_demo.sh: N_cycle 10 (10 passes), 5 samples, 200 steps
//   opendde_v2  OpenDDE 2.0.0: model_base.py unchanged and model_registry.py's opendde_v2 sets none of the three
//   helico      Helico, train.py's inference(): 10 cycles (10 passes), and inference.py's fold(): 5 samples, 200 steps
//   nucleo1     Nucleo 1.0.3, configs_base.py: N_cycle 10 (10 passes), sample_diffusion N_sample 5, N_step 200
//   mol1        Mol-1 442a4df, `mol pred` (batch_inference.py) and config/base.py: N_cycle 20 (20 passes: --recycles=19),
//               N_sample 5, N_step 200
//   intellifold2  IntelliFold 4e420db, run_intellifold.py: --recycling_iters 10 (backbone.py runs it + 1: 11 passes),
//               --num_diffusion_samples 5, --sampling_steps 200
//   rosettafold3  foundry's rf3 inference engine (inference_engine/rf3.yaml, inference_engines/rf3.py): n_recycles 10
//               (RF3.py's trunk loop runs that many: 10 passes), diffusion_batch_size 5, num_steps 50
//   openbind0   OpenFold3 0.5.0, of3_all_atom model_config.py: num_recycles 3 (model.py runs it + 1: 4 passes),
//               no_full_rollout_samples 5, no_full_rollout_steps 200
// Every family cf-af3 folds has a row; one added without a row is refused, never handed another model's settings
#pragma once
#include <string>

namespace lf {
// secondOrder: chai-lab's sampler takes a second denoiser call each step (chai1.py DiffusionConfig.second_order True,
// cf-af3 --chai-second-order)
struct RunDefaults { int recycles, samples, steps; bool secondOrder = false; };
inline bool nativeRunSettings(const std::string& dialect, RunDefaults& d) {
  struct Row { const char* name; RunDefaults d; };
  static const Row table[] = { {"alphafold3", {10, 5, 200}}, {"boltz2", {3, 1, 200}}, {"chai1", {3, 5, 200, true}},
                               {"protenix2", {9, 5, 200}}, {"opendde", {9, 5, 200}},
                               {"opendde_v2", {9, 5, 200}}, {"helico", {9, 5, 200}}, {"nucleo1", {9, 5, 200}}, {"mol1", {19, 5, 200}},
                               {"intellifold2", {10, 5, 200}}, {"rosettafold3", {9, 5, 50}}, {"openbind0", {3, 5, 200}} };
  for (const Row& r : table) if (dialect == r.name) { d = r.d; return true; }
  return false;
}
// cf-af2 --defaults: what ColabFold 1.6.3's colabfold_batch folds a model with when nothing is set - its None recycles
// and tolerance left to the model's config (colabfold/alphafold/models.py), and the depths of the config it RUNS, which
// is not always the model's own: load_models_and_params compiles model 3 (and model 1 with templates) and swaps every
// other model's weights into one of those, and predict_structure processes a monomer's features once, with the first
// model's runner. So every model folds at a compiled one's depths:
//   model_N_ptm          num_recycle 3, recycle_early_stop_tolerance 0 (off); max_msa_clusters 512, max_extra_msa 5120
//                        for all five (model_3_ptm's and model_1_ptm's: config.py's 1024 for 2 and 5 is never run; with a
//                        template ColabFold takes models 1 and 2 to 508 clusters, batch.py's pad_msa_clusters - see
//                        af2MsaLimit)
//   model_N_multimer_v3  num_recycle 20, recycle_early_stop_tolerance 0.5; num_msa 508, num_extra_msa 2048 for all five
//                        (model_3_multimer_v3's: config.py's 1152 for 4 and 5 is never run)
// ColabFold folds all five models of a family and ranks them; cf-af2 folds the one --model names
struct Af2RunDefaults { int recycles; double tolerance; int maxMsa, maxExtra; };
inline bool af2RunSettings(const std::string& model, Af2RunDefaults& d) {
  if (model.size() < 9 || model.compare(0, 6, "model_") || model[6] < '1' || model[6] > '5' || model[7] != '_') return false;
  const std::string kind = model.substr(8);
  if (kind == "ptm") { d = {3, 0.0, 512, 5120}; return true; }
  if (kind == "multimer_v3") { d = {20, 0.5, 508, 2048}; return true; }
  return false;
}

inline const char* nativeRunFamilies() { return "alphafold3, boltz2, chai1, protenix2, opendde, opendde_v2, helico, nucleo1, mol1, intellifold2, rosettafold3, openbind0"; }
}  // namespace lf
