// A VARIANT: a family's dialects.inc column under its own name, with named overrides - its own weights and widths
// (read off the blob's shapes, as every family's are) and in every other respect its family's network and
// featuriser. dialect.h derives its row; a family-keyed choice (an MSA builder, the run defaults' family) goes by
// familyBase(). An override names a row dialects.inc already has, written as its cells are.
//
//   opendde_v2  OpenDDE-v2 (OpenDDE 2.0.0, 2026-12): OpenDDE's network at c_s = c_z = 512. 2.0.0's featuriser
//               fills every empty template slot with the GAP restype when there is no template at all
//               (data/utils.py's dummy features, "aatype 31"); 1.1.0, which opendde's column is held to, gaps the
//               first and zero-pads the rest. With a real template both pad the rest with 0. And an unknown
//               polymer residue (UNK, N, DN) is a masked design position (data/design/model_view.py): every MSA row
//               GAP there but the query's, its profile from that, no deletions, no template atoms, a template's
//               restype UNK at a protein one (af3_export.h unknownMaskedTokens), which keeps the backbone's atoms alone.
//   helico      Helico (Open-Athena/helico, Apache-2.0): Protenix v1.0.0's network - c_z 128, its template stack's
//               triangle multiplication 128 wide on a 64-channel pair and four heads (read off the blob's shapes) -
//               plus a three-state contact table added into z_init (contact_conditioning/weights: 0 unknown, 1 no
//               contact, 2 contact) and a shift bias at every adaptive LayerNorm (single_cond_bias/bias: its norm_s
//               has a bias Protenix's does not, and the shift half of it folds nowhere else). Trained MSA-free
//               (msaFree): no MSA module, and s_inputs' profile and deletion_mean zero (model/features.py). Its
//               reference conformers are the CCD's ideal coordinates centred per reference space and never turned
//               or moved (data.py's to_features): not Protenix's CCD-cache conformers or its random_transform
//               And no MC dropout on the recycled pair: Protenix applies one at inference (0.4, on 40% of seeds),
//               Helico's trunk loop none (model.eval(); model/helico.py predict) - inherited, it cost those seeds 3.5
//               pLDDT. No alignment and no template either (af3_export.h refuses both): Helico's template embedder
//               only ever builds Protenix's four empty slots (model/template.py)
//               Modified residues and ligand atoms are UNK (20) in data.py to_features, not Protenix's CCD restype.
//   nucleo1     Nucleo (nucleo_post_casp v1.0.3, Apache-2.0): Protenix v1.0.0's network - c_s 384, c_z 128, c_m 64 -
//               retrained for RNA. z_init is read off s_init (pairInitFromSingle: linear_no_bias_zinit1/2 take
//               s_init, as OpenDDE's do), no MC dropout on the recycled pair, and every polymer chain is its own
//               entity (entityKey chain: two copies of one RNA are entities 0 and 1; ligands group as before).
//               Its MSA is Protenix's with RNA and query-only differences (familyMsa nucleo, protenix_pool.h):
//               FeatureAssemblyLine runs even without an alignment (two query rows when <= 1 distinct protein chain,
//               one when >= 2 trigger pairing deduplication), an RNA chain's alignment alone is read, and paired rows
//               go AFTER a protein chain's unpaired ones when nothing is paired across chains
//               (msa_featurizer.py merge_single_protein_paired_msa). N and DN, which have no base, are represented
//               by C1' (nucleicUnknownRepC1). Its summary adds ptm_rna, the pTM over RNA tokens at US-align's RNA
//               d0 (rnaPtm; ptm.h d0Rna). Its target_feat stays 447 wide (targetDnClass false; protenixDnClass stays
//               inherited true so DNA unknown maps to MSA slot 31). Its two conditioning modules (nucleo_cond.h) are
//               walked when the bundle carries them and are exact no-ops with no input: the RnaTemplateEmbedder
//               (rnaTemplateEmbedder: up to four slots of RNA C1' coordinates, in place of the protein template
//               embedder, which the bundle has none of) and the ContactMapModule (contactMapModule: a signed contact
//               map from a dot-bracket secondary structure or listed pairs; constraintFamily nucleo)
// (included by dialect.h inside namespace lf)

struct FamilyVariant {
  const char* name;
  const char* base;
  std::vector<std::pair<const char*, const char*>> set;   // dialects.inc row -> cell
};

inline const std::vector<FamilyVariant>& familyVariants() {
  static const std::vector<FamilyVariant> v = {
      {"opendde_v2", "opendde", {{"emptyTemplateGapAll", "true"}, {"unknownMasked", "true"}, {"ccdUnknownResidue", "false"}}},
      {"helico", "protenix2", {{"msaFree", "true"}, {"dedupeSelfMsa", "true"}, {"protenixConformers", "false"}, {"translateConformers", "false"}, {"ccdIdealConformers", "true"},
                              {"ccdRestype", "false"}, {"targetDnClass", "false"}, {"protenixDnClass", "false"},
                              {"atomizedUnknownRestype", "s:nucleic"}, {"entityKey", "s:helico"},
                              {"dropTerminalAtoms", "s:protein"},
                              {"recycleMcDropout", "null"}, {"recycleMcDropoutOdds", "null"},
                              {"mseResidue", "null"}}},   // (Helico's MSE is not read against its featuriser: refused, as before)
      {"nucleo1", "protenix2", {{"pairInitFromSingle", "true"}, {"recycleMcDropout", "null"}, {"recycleMcDropoutOdds", "null"},
                                {"targetDnClass", "false"}, {"entityKey", "s:chain"}, {"familyMsa", "s:nucleo"}, {"protenixUnpairedMsa", "false"},
                                {"nucleicUnknownRepC1", "true"}, {"rnaPtm", "true"},
                                {"rnaTemplateEmbedder", "true"}, {"contactMapModule", "true"}, {"constraintFamily", "s:nucleo"}}},
  };
  return v;
}
