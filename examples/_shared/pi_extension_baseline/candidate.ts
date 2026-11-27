// Frozen baseline Pi extension: no behavior changes; harness defaults apply.
// meta_harness optimizes this file under a replace_file mutation policy.
// One-time preparation (see pi_qwen_meta_harness_ale.yaml):
//   git init && git add candidate.ts && git -c user.name=Hebe \
//     -c user.email=hebe@example.invalid commit -m "Baseline Pi extension"
export default function (pi) {
  pi.on("session_start", async () => {});
}
