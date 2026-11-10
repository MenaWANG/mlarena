# Dependency policy for an open-source package

## Mandatory review before every version bump

Read this policy before changing MLArena's version, preparing a release, or
changing its published dependency constraints. Apply it to patch releases as well
as minor and major releases. A version bump does not itself justify upgrading
dependencies or changing the environments users may install into.

MLArena is an open-source library. Its maintainers' development environment and
its users' supported installation environments are separate concerns.

## Keep three things distinct

| Concern | Source of truth | Meaning |
| --- | --- | --- |
| Development baseline | `poetry.lock` and the actual development environment | A reproducible set of versions for development, tests, and builds. An existing environment can drift from the lock file. |
| Published installation range | Dependency and Python constraints in `pyproject.toml`, verified in the built distribution metadata | The versions a downstream installer is allowed to resolve, together with the user's other dependencies. |
| Compatibility evidence | CI and isolated installation/integration checks | The combinations actually tested, including their Python versions, resolved dependencies, platforms, and limitations. |

Normal downstream `pip install mlarena` uses the published package metadata;
it does not reproduce this repository's Poetry lock file or install its Poetry
development group. Optional extras apply when selected. Build requirements are
another separate concern and must not be confused with runtime requirements.

## Rules for dependency decisions

1. **Maintain a current, reproducible development baseline.** Refresh locked
   dependencies deliberately and run appropriate checks. Updating the lock file
   does not require raising the public minimum versions.
2. **Keep public constraints as broad as compatibility evidence supports.**
   Choose minimum versions from required APIs, behavior, Python compatibility,
   and test results. Do not copy the development environment's versions into
   the package's minimum requirements.
3. **Use upper bounds or exclusions for a documented reason.** Examples include
   a demonstrated incompatibility or a specific security issue. A newer major
   release warrants investigation, not an automatic permanent cap. Lack of
   testing is an evidence gap, not proof of incompatibility.
4. **Treat narrowing the installation range as a public compatibility decision.**
   Raising a dependency or Python minimum, adding a cap, or excluding versions
   can prevent existing users from upgrading. Explain the reason and user impact,
   follow the project's release/versioning policy, and update relevant guidance.
   Discuss an unexpected support-policy change with the project maintainer before
   implementing it.
5. **Resolve dependencies for each supported Python version.** The newest
   release of a dependency may require a newer Python than MLArena's oldest
   supported version. Test compatible branches rather than silently dropping
   Python support or assuming one dependency set fits every interpreter.
6. **Do not use a successful locked-environment test as proof of the full range.**
   Passing tests establishes evidence for that environment and those code paths;
   it does not establish every allowed version combination or deployment target.

## Security review

Keep the following findings separate:

- Vulnerabilities in locked packages: relevant to environments using those
  versions, including our development environment.
- Vulnerabilities in the actual installed environment: its versions may differ
  from the lock file.
- Vulnerabilities permitted by published constraints: potentially relevant to
  downstream users whose resolver selects affected versions.

For each actionable finding, check the advisory's affected/fixed versions,
affected functionality, and exploitation conditions. Distinguish runtime,
development-only, build-tool, and optional-extra exposure. Count duplicate
advisories consistently; a scanner finding is not proof that MLArena exposes the
vulnerable code path or that every user is affected.

Decide explicitly whether to refresh the development baseline, recommend a safe
version to users, change published constraints, or combine these actions. A
lock-file fix alone does not protect downstream installations. Conversely, a
development-tool advisory alone does not justify narrowing runtime dependencies.
The oldest functionally compatible version and the recommended secure version
are different concepts; explain any decision to retain an affected allowed range.

## Compatibility validation

- Keep the locked baseline reproducible and verify dependency consistency.
- Exercise the minimum supported dependency boundary and the latest compatible
  dependency sets across supported Python versions. Use targeted integration
  checks for important APIs, major upgrades, serialization, and optional extras.
  The full Cartesian product of every historical dependency version is not
  required.
- Minimum versions must form a mutually resolvable environment. If individual
  declared floors cannot coexist, resolve a feasible boundary and investigate
  the individual floors separately; do not claim that all minimums were tested.
- A job that upgrades only MLflow demonstrates a MLflow boundary, not the latest
  scientific Python stack. A documentation smoke check does not replace the full
  compatibility suite.
- Check the built wheel's `Requires-Python`, `Requires-Dist`, and extras metadata,
  then install the wheel into a clean environment and run meaningful smoke or
  integration checks without relying on the development group or editable source.
- Keep validation environments and outputs isolated from the working development
  environment. Use managed temporary resources and clean them up. `.dev` is for
  useful retained work, not disposable environments, caches, or test outputs.

## Checklist for each version bump

- [ ] Read this policy before editing the version or dependency constraints.
- [ ] Review the development baseline, public installation range, and existing
      compatibility evidence separately.
- [ ] Review security findings and upstream compatibility changes relevant to
      this release; distinguish actual exposure from version-only matches.
- [ ] Decide separately which lock-file updates and public constraint changes,
      if any, are needed. Record reasons; leave constraints unchanged when there
      is no justified change.
- [ ] Review CI coverage for the declared Python/dependency boundaries. Run
      release checks appropriate to the change and identify any evidence gaps.
- [ ] Verify final distribution metadata and a clean wheel installation.
- [ ] Record the tested source revision, Python/platform and resolved dependency
      versions, results, limitations, and public compatibility decisions in the
      release checklist or review notes. Use repository-relative references;
      omit personal-machine paths and unnecessary local identifiers.
- [ ] Update release notes and installation/upgrade guidance where user-facing
      compatibility or security recommendations change.

If validation reveals an unexpected incompatibility or requires changing the
support policy, explain the evidence and options to the project maintainer before
proceeding.
Never silently turn an untested range into a verified compatibility claim.
