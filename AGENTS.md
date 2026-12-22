# Release and dependency work

Before any MLArena version bump, release preparation, or change to published
dependency constraints, read `docs/dependency-policy.md`
and apply its per-release checklist. This applies to patch releases too.

The policy is version-controlled and included in the public documentation.
Its core principles are:

- Keep the reproducible development environment (`poetry.lock`), published
  installation constraints (`pyproject.toml` and distribution metadata), and
  actual compatibility evidence separate.
- Updating locked development versions does not automatically justify raising
  public minimums. Justify public constraints with API requirements, documented
  incompatibilities, security findings, and tests.
- Review minimum and latest compatible dependency boundaries across supported
  Python versions. State coverage gaps and distinguish version-only security
  findings from actual exposure.
- Explain the reason and user impact of narrowing the supported installation
  range; discuss unexpected support-policy changes with Mena before proceeding.
- Verify final distribution metadata and a clean wheel installation before
  release. Leave Git staging to Mena.
