<!-- markdownlint-disable MD024 -- duplicate headings are standard in changelogs -->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

### Changed

### Deprecated

### Removed

### Fixed

### Security

## [0.54.0] - 2026-12-29

### Added

- scan a folder for image relationships (#684) (9b6c15f)

## [0.53.0] - 2026-12-29

### Added

- expand image copy pairs on demand (#680) (37fb4f4)
- group exact image copies and related pictures for scans (#678) (391a5a6)

### Changed

- **deps**: update dependency lgtm-hq/lgtm-ci to v0.131.1 (patch) (#681) (4c99faf)

### Fixed

- **config**: preserve one-line YAML lists and quote ambiguous text (#683) (6086b62)

## [0.52.1] - 2026-12-29

### Fixed

- **cli**: recheck missing directories and refuse unsafe settings writes first (#677)
  (d0c10ca)

## [0.52.0] - 2026-12-29

### Added

- **dedup**: suggest best copies using ordered preservation rules (#669) (27fe417)

### Changed

- count skipped image pairs and save hash progress in chunks (#673) (a8ee14c)
- **dedup**: check simulated phone exports, messages, screenshots and edits (#674)
  (1ce9422)
- **storage**: count only the lookups the classifier makes (#672) (c169ddc)

## [0.51.1] - 2026-12-29

### Changed

- **hash**: give the wide-colour profile a fixed time (#667) (6aa2246)

### Fixed

- **config**: write JSON settings and refuse unsupported formats (#671) (a409619)
- **config**: keep rejected settings from changing the active configuration (#666)
  (80176da)
- **cache**: preserve hashes for unavailable files during pruning (#664) (e08d91c)
- A rejected setting can no longer change the active configuration. Settings models are
  now frozen and expose tuples for list fields. Python callers that assigned fields
  directly should use `winnow.config.with_changes(config, changes)` instead.
- `cache prune` keeps entries under missing or inaccessible directories by default. Use
  `--include-unavailable` to remove them too. Only confirmed paths are pruned.

## [0.51.0] - 2026-12-29

### Added

- **dedup**: verify proposed image pairs and keep their evidence (#659) (e8272e6)

### Fixed

- **report**: keep the run's times when it is exported again (#661) (1416ac6)
- **cli**: ask only for settings that work in init (#662) (064ea77)

## [0.50.0] - 2026-12-29

### Added

- **hash**: compare pictures in one colour space (#655) (baadadc)

### Fixed

- **media**: read video details through the bounded runner (#656) (7851ec3)

## [0.49.0] - 2026-12-29

### Added

- **dedup**: find square crops and notice missing strips (#651) (7adb1f3)

## [0.48.1] - 2026-12-29

### Fixed

- **pipeline**: leave the session log alone when opening it (#652) (cd12601)

## [0.48.0] - 2026-12-29

### Added

- **hash**: prove that two photos have exactly the same content (#646) (2979e00)

### Fixed

- **fs**: stop clean when it cannot confirm its folder (#649) (3cfbf15)

## [0.47.1] - 2026-12-29

### Fixed

- **fs**: finish an undo that stopped halfway (#645) (0673d29)

## [0.47.0] - 2026-12-29

### Added

- **dedup**: verify picture pairs against the strictest profile (#639) (dff6ce3)

### Fixed

- **dedup**: notice one changed digit in scans and small print (#641) (78ed7c7)
- **fs**: give up a file only when its copy on the other disk is right (#642) (356389e)

## [0.46.0] - 2026-12-29

### Added

- **dedup**: measure what changed in an aligned picture pair (#629) (7ad213a)

### Fixed

- **fs**: keep a file that is saved while it is being replaced or deleted (#633)
  (b45444d)

## [0.45.0] - 2026-12-29

### Added

- **dedup**: propose cropped copies using fixed parts of a picture (#630) (9719ee4)

### Fixed

- **pipeline**: refuse to delete or overwrite without a backup (#631) (6c1d87a)

## [0.44.1] - 2026-12-29

### Fixed

- **pipeline**: keep newer files when undoing a move, copy or delete (#627) (72a3c12)

## [0.44.0] - 2026-12-29

### Added

- **hash**: add cached keys for fixed parts of a picture (#623) (b79b616)
- **dedup**: align picture pairs across orientations and per-axis scale (#622) (4e3f126)

### Fixed

- **fs**: never overwrite a file that appears during a move or copy (#624) (680c09d)

## [0.43.0] - 2026-12-29

### Added

- **dedup**: propose bordered copies and screenshots as candidates (#619) (7e6ed82)

## [0.42.0] - 2026-12-29

### Added

- **dedup**: propose rotated and mirrored copies as candidates (#616) (3a1b2d5)

### Fixed

- **fs**: find files a link hides behind an exclude pattern (#618) (03f6a73)

## [0.41.0] - 2026-12-29

### Added

- **hash**: hash a picture in all eight orientations from one decode (#612) (131b6f0)

### Changed

- **deps**: update lintro to 0.195.1 (patch) (#613) (7c50731)

### Fixed

- **fs**: notice a folder above the root that moved during a scan (#614) (29c6a87)

## [0.40.4] - 2026-12-29

### Fixed

- **fs**: check set-aside files and folders before an undo changes anything (#610)
  (f513cde)

## [0.40.3] - 2026-12-28

### Changed

- make the pull request template short on top (#606) (73716ef)

### Fixed

- **classify**: let live-photos look at the same files as stats (#608) (4bb2f8e)
- **dedup**: find every pair of similar hashes without comparing them all (#607)
  (ed9f226)

## [0.40.2] - 2026-12-28

### Fixed

- **media**: use the shared EXIF, SVG and extension rules everywhere (#603) (b695148)

## [0.40.1] - 2026-12-28

### Changed

- generate picture copies with known relationships (#598) (841f351)

### Fixed

- **fs**: leave no hidden file behind when a later step moves its folder (#597)
  (65c3382)

## [0.40.0] - 2026-12-28

### Added

- **models**: add relationship tiers and their pure rules (#594) (3de17b4)

## [0.39.5] - 2026-12-28

### Fixed

- **classify**: give a result for an image with damaged EXIF (#593) (6a18ef3)
- **fs**: remove folders on exFAT with accented names or older Python (#592) (86b11f7)

## [0.39.4] - 2026-12-28

### Fixed

- **media**: bound EXIF reads so a crafted photo cannot hang (#590) (a2c6b60)
- **media**: reject non-SVG XML and negative-width DIBs as images (#589) (ec1d296)

## [0.39.3] - 2026-12-28

### Fixed

- **cli**: show no library debug output unless asked (#581) (1a9fd85)
- **fs**: visit real folders before links when links are followed (#586) (256d05c)
- **dedup**: keep algorithms and comparison profiles in finder partitions (#580)
  (bc6eb7a)

## [0.39.2] - 2026-12-28

### Fixed

- **security**: accept an allowed root reached through a symlinked parent (#578)
  (82ac657)
- **hash**: stop treating stat cache keys as content identity (#577) (8b2ec7d)
- **pipeline**: validate command fields without boolean coercion (#576) (06d2119)

## [0.39.1] - 2026-12-28

### Changed

- run the test suite in parallel, locally and in CI (#572) (2454be0)

### Fixed

- **fs**: keep a newer file when a copy or delete rolls back (#566) (52c5096)
- **media**: open every image through one safe opener (#573) (e2ae27d)

## [0.39.0] - 2026-12-28

### Added

- **media**: resolve the capture date from evidence with named rules (#486) (1700177)

### Fixed

- **media**: read HEIC EXIF with a bounded reader so a damaged file cannot hang (#565)
  (4085d90)

## [0.38.4] - 2026-12-28

### Fixed

- **media**: record every EXIF, GPS and IPTC date of a still image as evidence (#485)
  (ca44d84)
- **fs**: keep the original when a move rollback meets a recreated source (#556)
  (e16cdaf)
- **hash**: normalize EXIF orientation before image comparison (#561) (8d154e9)

## [0.38.3] - 2026-12-28

### Fixed

- **media**: identify stats and info files by content over Discovery's walk (#490)
  (d0e37b0)

## [0.38.2] - 2026-12-28

### Changed

- **deps**: update dependency lgtm-hq/lgtm-ci to v0.131.0 (minor) (#549) (d34a097)

### Fixed

- **lint**: type-check against the locked dependencies in CI (#554) (7a556ab)

## [0.38.1] - 2026-12-28

### Changed

- **ci**: generate the egress reference from pinned lgtm-ci (#552) (57ce5c8)
- **deps**: update lintro to 0.195.0 (minor) (#550) (7bcf82b)
- **deps**: update dependency lgtm-hq/lgtm-ci to v0.130.0 (minor) (#534) (d6b9ce9)
- **deps**: update lintro to 0.194.0 (minor) (#535) (655b093)
- **deps**: update dependency lgtm-hq/lgtm-ci to v0.129.0 (minor) (#523) (db9c225)
- **deps**: update python:3.15-slim docker digest to 0f67aa5 (#530) (fbda057)
- **deps**: update lintro to 0.193.0 (minor) (#533) (d0a2c3b)
- **security**: time-box the unfixed pillow ImageMath advisory (#532) (ca4e265)
- **deps**: update lintro to 0.192.0 (minor) (#529) (1d28165)
- **deps**: update lintro to 0.191.0 (minor) (#528) (8b92c5d)
- **deps**: lock file maintenance (#527) (7cbedfe)
- **deps**: update python:3.15-slim docker digest to 614f360 (#526) (5829ec4)
- **deps**: update python:3.15-slim docker digest to 5983850 (#525) (ca86c7d)
- **deps**: update python:3.15-slim docker digest to edf7a16 (#524) (a269e1b)
- **deps**: update step-security/harden-runner action to v2.24.1 (patch) (#522)
  (427d5cc)
- **deps**: catch up on all Renovate updates (#521) (52dfdf8)
- **deps**: lock file maintenance (#518) (a409b1f)
- **deps**: update dependency astral-sh/uv to 0.13.17 (patch) (#508) (473d85e)
- **deps**: update dependency lgtm-hq/lgtm-ci to v0.125.0 (minor) (#510) (ca09ea7)
- **deps**: update lintro to 0.190.0 (minor) (#515) (941febb)
- **deps**: catch up on all Renovate updates (#517) (489d8cc)
- **deps**: lock file maintenance (#516) (5358e2a)
- **deps**: update lintro to 0.189.0 (minor) (#514) (a13040f)
- **deps**: update lintro to 0.188.2 (minor) (#513) (44928ad)
- **deps**: update lintro to 0.187.0 (minor) (#499) (e525551)
- **deps**: update python:3.15-slim docker digest to b70a7fb (#512) (3cb7d28)
- **deps**: catch up on all Renovate updates (#511) (d9e5e74)
- **deps**: catch up on all Renovate updates (#507) (42c9fed)
- **deps**: catch up on all Renovate updates (#506) (3f82d68)
- **deps**: update python:3.15-slim docker digest to 41ffdbb (#504) (c31e387)

### Fixed

- **media**: make the default media type fallback reproducible across hosts (#480)
  (7b92052)
- **security**: restore Gitleaks default detector rules (#551) (ac5a763)

## [0.38.0] - 2026-12-09

### Added

- **media**: add the evidence model and its collector (#479) (88ded29)

### Changed

- **typos**: ignore commit SHAs in the generated changelog (#503) (be8aa09)
- **deps**: update python:3.15-slim docker digest to 61aca6f (#502) (d0dcabf)
- **deps**: catch up on all Renovate updates (#501) (3b851e1)
- **deps**: lock file maintenance (#500) (fde38ba)
- **deps**: update lintro to 0.184.0 (minor) (#341) (35862aa)
- **deps**: lock file maintenance (#498) (7d8e76e)
- **deps**: update python:3.15-slim docker digest to 08a4c22 (#497) (fd84644)
- **deps**: update python:3.15-slim docker digest to 63bb298 (#494) (de38088)
- **deps**: update python:3.15-slim docker digest to 1c670c3 (#493) (c1a09de)
- **test**: run the test suite on macOS as well as Linux (#476) (2e682f8)
- **media**: bound detection timing tests by CPU time (#478) (470e92d)

## [0.37.21] - 2026-11-23

### Fixed

- **ci**: use lgtm-ci egress presets where they do not widen access (#473) (e7986f1)

## [0.37.20] - 2026-11-23

### Fixed

- **ci**: fail the GHCR cleanup when the package probe errors (#470) (ae2674e)

## [0.37.19] - 2026-11-23

### Changed

- **deps**: bring every dependency and CI pin up to date (#466) (e0fe337)

### Fixed

- **ci**: stop release jobs when network hardening is not enforcing (#467) (34ff4e1)

## [0.37.18] - 2026-11-23

### Fixed

- **media**: detect media from winnow's own signature table (#454) (be2ec20)

## [0.37.17] - 2026-11-23

### Changed

- **lint**: teach the spell-checker that trak is a box name (#456) (4739f39)

### Fixed

- **config**: make config set change only the key it was asked to change (#448)
  (d6712af)

## [0.37.16] - 2026-11-23

### Fixed

- **media**: detect ISO-BMFF images, audio and video from their structure (#449)
  (e60bca5)

## [0.37.15] - 2026-11-23

### Changed

- **media**: export the runner's time-out exception (#447) (6b602a8)
- **lint**: teach the spell-checker that caf is a container name (#446) (6e391f9)

### Fixed

- **cli**: make clean remove exactly the directories the user confirmed (#444) (802e805)

## [0.37.14] - 2026-11-23

### Changed

- **deps**: lock file maintenance (#439) (d333756)
- **deps**: update docker/dockerfile:1 docker digest to 572cebb (#438) (fdb5498)

### Fixed

- **media**: read audio facts with guarded ffprobe and remove mutagen and tinytag (#436)
  (7990119)

## [0.37.13] - 2026-11-17

### Changed

- **deps**: update ghcr.io/astral-sh/uv docker tag to 0.13.9 (patch) (#433) (b71e6e1)

### Fixed

- **deps**: replace the config backend and update every dependency (#427) (b276104)

## [0.37.12] - 2026-11-17

### Fixed

- **ci**: rerun failed jobs once after an infrastructure failure (#418) (c005978)

## [0.37.11] - 2026-11-17

### Fixed

- **release**: report a failed release as an issue (#424) (808665a)

## [0.37.10] - 2026-11-17

### Fixed

- **ci**: keep the gate on main from failing while a release awaits approval (#423)
  (d340cac)

## [0.37.9] - 2026-11-16

### Fixed

- **ci**: correct network allow-lists that block tag releases and fail the Docker build
  (#420) (5d086a8)

## [0.37.8] - 2026-11-16

### Changed

- **ci**: add file breakdown comments and bounded comment history (#415) (42678c1)
- **deps**: update dependency lgtm-hq/lgtm-ci to v0.99.0 (minor) (#344) (aeab37a)
- **workflows**: grant actions read to the callers newer lgtm-ci requires (#413)
  (08012df)
- **ci**: validate gate pins without hard-coding a release SHA (#411) (f2977a7)
- **deps**: lock file maintenance (#410) (9396f08)
- **deps**: update ghcr.io/astral-sh/uv docker tag to 0.13.8 (patch) (#347) (f806cea)
- **deps**: lock file maintenance (#346) (3628611)
- **deps**: update python:3.15-slim docker digest to 65a65fc (#343) (8691abf)
- **deps**: update step-security/harden-runner action to v2.22.4 (patch) (#345)
  (0ead9d3)
- **deps-dev**: update dependency lintro to 0.177.18 (patch) (#337) (92eb371)
- **deps**: update dependency lgtm-hq/lgtm-ci to v0.85.0 (minor) (#339) (395a110)
- **deps**: update dependency lgtm-hq/lgtm-ci to v0.84.1 (minor) (#318) (2834de7)
- **deps-dev**: update dependency lintro to 0.177.12 (patch) (#336) (c293b90)
- **deps-dev**: update dependency lintro to 0.177.10 (patch) (#335) (39ed391)
- **deps**: update python:3.15-slim docker digest to 8c13a3f (#331) (982aaba)
- **deps-dev**: update dependency lintro to 0.177.9 (patch) (#334) (7739e26)
- **deps-dev**: update dependency lintro to 0.177.8 (minor) (#328) (6622279)
- **deps**: update ghcr.io/astral-sh/uv docker tag to 0.13.7 (patch) (#332) (d26121b)
- **deps**: lock file maintenance (#330) (ae1dfae)
- **deps**: lock file maintenance (#313) (5642bcf)
- **deps**: update dependency ubuntu to 26.04 (major) (95a9d58)
- **deps**: update ghcr.io/astral-sh/uv docker tag to 0.13.6 (patch) (#314) (1d11975)
- add all-checks gate workflow (#309) (55067a5)

### Fixed

- **ci**: report failed main and scheduled runs as issues (#416) (543d7d7)

## [0.37.7] - 2026-10-29

### Changed

- restore block egress policy and pin lgtm-ci v0.79.2 (#322) (d867edb)

### Fixed

- **release**: pin attestation signer to lgtm-ci's build reusable (#326) (dff7481)

## [0.37.6] - 2026-10-29

### Changed

- adopt lgtm-ci v0.79.0 and map CODEX_AUTH_JSON for subscription reviews (#320)
  (491ac0a)
- **deps**: update python docker tag to 3.15 (minor) (#292) (5ef926f)
- **deps**: update step-security/harden-runner action to v2.22.3 (patch) (#319)
  (02213dd)
- **deps**: update lgtm-hq/lgtm-ci to v0.78.1 (#317) (4685748)
- **deps**: update ghcr.io/astral-sh/uv docker tag to 0.13.5 (patch) (#311) (f081097)
- **deps**: update dependency ubuntu to 26.04 (major) (#290) (14b19b9)
- **actionlint**: allow ubuntu-26.04 runner labels (#306) (1fc78da)
- **deps**: update dependency lgtm-hq/lgtm-ci to v0.78.0 (minor) (#307) (bdc0482)
- **deps**: update python:3.14-slim docker digest to fbecd46 (#305) (aeb4117)
- **deps**: update python:3.14-slim docker digest to 29e1fe7 (#304) (a03d4ad)
- **deps-dev**: update dependency lintro to 0.173.1 (minor) (#303) (a6fd9b0)
- **deps**: update pypa/gh-action-pypi-publish action to v1.14.3 (patch) (#299)
  (cd6ed5b)
- **deps**: update ghcr.io/astral-sh/uv docker tag to 0.13.4 (patch) (#298) (fb6e0b7)
- **deps**: update step-security/harden-runner action to v2.22.2 (patch) (#297)
  (6325b3a)
- **deps**: update ghcr.io/astral-sh/uv docker tag to 0.13.3 (patch) (#296) (dcd926b)
- **deps**: lock file maintenance (#295) (a2b3b72)
- **deps**: update ghcr.io/astral-sh/uv docker tag to 0.13.1 (patch) (#293) (7f38421)
- **deps**: update dependency lgtm-hq/lgtm-ci to v0.77.7 (patch) (#291) (270838a)
- **deps**: update actions/checkout action to v7.0.1 (major) (#289) (c0d0e68)
- **deps**: update dependency lgtm-hq/lgtm-ci to v0.77.5 (minor) (#284) (aeff624)
- **deps**: update python docker tag to 3.14 (minor) (#287) (2d4016e)
- **deps**: update ghcr.io/astral-sh/uv docker tag to 0.13.0 (minor) (#285) (0e4fa86)
- **deps-dev**: update dependency lintro to 0.171.3 (minor) (#283) (a9fffba)
- **deps**: update python:3.13-slim docker digest to 70729b4 (#288) (8e358fd)
- **deps**: update github-actions (#286) (f65fbca)
- **deps**: pin docker/dockerfile docker tag to 4edf897 (#280) (06cefbb)
- **deps**: update python:3.13-slim docker digest to 3dd7cc1 (#281) (108a9ff)
- **ci**: remove dead self-hosted Renovate workflow (#272) (0b5df79)

### Fixed

- **ci**: allow "certifi" in typos check (#324) (bbf9299)
- **ci**: cover remaining reusable calls with audit egress (#316) (8ca1a66)
- **ci**: temporarily switch harden-runner egress to audit (#315) (21992e3)
- **deps**: bump certifi to 2026.10.19 (GHSA-6q48-6c7w-9gw2) (#301) (a65922d)

## [0.37.5] - 2026-10-03

### Fixed

- **deps**: resolve open security advisories (#278) (b8eca87)

## [0.37.4] - 2026-09-07

### Fixed

- **hash**: rehash files whose cached digest is malformed instead of failing them
  forever (#265) (0939f2d)

## [0.37.3] - 2026-09-07

### Fixed

- **pipeline**: Discovery must skip non-regular files and not inventory a symlink target
  twice (#263) (072b003)

## [0.37.2] - 2026-09-07

### Fixed

- **cli**: show WinnowError details in the error panel and stop the circular config hint
  (#259) (7507ed8)

## [0.37.1] - 2026-09-07

### Fixed

- **classify**: read the Live Photo content identifier from HEIC stills via Pillow
  (#261) (db368d3)

## [0.37.0] - 2026-09-07

### Added

- **cli**: cache show/clear/prune over the hash cache (#48 PR A) (#239) (9e9bd64)

## [0.36.1] - 2026-09-07

### Fixed

- **media**: read EXIF capture dates via Pillow so HEIC photos are dated (#246)
  (036167c)

## [0.36.0] - 2026-09-07

### Added

- **hash**: batch hasher hash_media_files (#45 PR A) (#237) (df27b2a)

## [0.35.0] - 2026-09-07

### Added

- **hash**: add ContentHasher for exact MD5/SHA-256 file digests (#236) (379666a)

## [0.34.0] - 2026-09-07

### Added

- **classify**: AI-generated metadata heuristics (#73 PR A) (#234) (9c042bc)

## [0.33.0] - 2026-09-07

### Added

- **pipeline**: plugin registry + event bus (#63 PR A) (#232) (fbdc36f)

## [0.32.0] - 2026-09-07

### Added

- **pipeline**: Discovery step (#53 PR B) (#233) (f014510)

## [0.31.0] - 2026-09-07

### Added

- **cli**: live-photos command (#67 PR B) (#228) (5a266d6)

## [0.30.0] - 2026-09-07

### Added

- **media**: captured_at + metadata schema version (#36 PR B) (#226) (4e6f97f)

## [0.29.0] - 2026-09-06

### Added

- **pipeline**: SQLite session log + user_data_dir (#49 PR A) (#223) (b57f9c9)

## [0.28.0] - 2026-09-06

### Added

- **report**: report export from pipeline (#222) (4a74316)

## [0.27.0] - 2026-09-06

### Added

- **cli**: shared option decorators and cross-command flag conventions (#221) (2416dcb)

## [0.26.0] - 2026-09-06

### Added

- **hash**: PerceptualHasher protocol + cache key identity (#39 PR A) (#220) (7763e24)

### Changed

- **cli**: move clean/info/stats domain logic into winnow.fs and winnow.media (#229)
  (aa4baa7)

## [0.25.0] - 2026-09-06

### Added

- **pipeline**: step contract — Step, RunState, StepEvents, OrganizeSettings (#53 PR A)
  (#215) (db4851e)

## [0.24.0] - 2026-09-06

### Added

- **classify**: special-folder route resolver (#69 PR A) (#211) (83a2e8e)

## [0.23.0] - 2026-09-06

### Added

- **classify**: Live Photo pair detector + maker-note/video tag readers (#67 PR A)
  (#210) (fccef1b)

### Changed

- **cli**: use winnow.cli.console as the only Rich console factory (#224) (b6f1bd8)

## [0.22.0] - 2026-09-06

### Added

- **media**: metadata extraction service (#36 PR A) (#207) (eef88e9)

## [0.21.0] - 2026-09-06

### Added

- **cli**: one exit-code table and a root handler for WinnowError and Ctrl-C (#209)
  (83d9937)

## [0.20.1] - 2026-09-06

### Changed

- **deps**: remove the empty cv optional extra and its doctor probe (#205) (054359c)

### Fixed

- **config**: drop dead cache TTL/size settings and open the hash cache from config
  (#206) (76129ab)

## [0.20.0] - 2026-09-06

### Added

- **report**: add a stepwise SQLite schema migration runner shared by all stores (#203)
  (94971aa)

## [0.19.1] - 2026-09-06

### Changed

- **ci**: state that integration tests are opt-in locally and always run in CI (#198)
  (7fc2ef5)
- **hash**: one hamming_distance and one perceptual-digest parser across hash and dedup
  (#204) (c6cafd5)
- **typing**: remove the four type: ignore comments and guard against new ones (#199)
  (3f4bfa2)
- **core**: keep one SymlinkPolicy enum shared by config and PathValidator (#201)
  (2f20760)
- **ci**: adopt latest lgtm-ci (v0.69.x) — core workflows pinned to v0.52.3 (#202)
  (994eb9b)

### Fixed

- **cli**: stop --help from printing docstring Args/Raises sections (#200) (fcabdfe)

## [0.19.0] - 2026-08-26

### Added

- add org AI review via lgtm-ci reusable (#176) (127bf78)

### Changed

- **lint**: enforce module and function complexity budgets (#175) (5181b22)
- **fs**: split transaction into per-operation modules (#174) (7da57a9)

## [0.18.0] - 2026-07-18

### Added

- **media**: detect media types via content sniffing with MIME and override fallbacks
  (#171) (f47c78e)

### Changed

- **fs**: deduplicate shared cleanup and tombstone helpers (#172) (91bac95)
- **config**: split loader into path, reader, env, and writer modules (#170) (fda75d7)

## [0.17.0] - 2026-07-18

### Added

- **dedup**: duplicate finder and quality comparator (#154) (749e241)

## [0.16.0] - 2026-07-18

### Added

- **classify**: screenshot and photo/graphic classifiers (#151) (10e1f49)

## [0.15.0] - 2026-07-18

### Added

- **cli**: clean, info, and stats commands (#150) (8c330f0)

## [0.14.0] - 2026-07-18

### Added

- **media**: image, video, and audio processors (#144) (00c60de)

## [0.13.0] - 2026-07-18

### Added

- **report**: SQLite v2 report schema with FTS5 (#149) (9fae6ce)

## [0.12.0] - 2026-07-18

### Added

- **hash**: SQLite content-addressable perceptual-hash cache (#142) (86cff41)

## [0.11.0] - 2026-07-18

### Added

- **cli**: config command, init, and interactive REPL (#152) (eeaa434)

## [0.10.0] - 2026-07-18

### Added

- **pipeline**: reversible commands and PipelineContext DI (#146) (c2d46f4)

## [0.9.0] - 2026-07-18

### Added

- **hash**: image perceptual hasher (pHash/dHash/aHash/wHash) (#147) (63243e3)

### Changed

- **adr**: add ADR 0002 native hashing decision (#153) (5408274)
- **cli**: add CLI command reference (#148) (94916c8)
- **quality**: property-based tests for security-sensitive utilities (#145) (deb6fe9)

## [0.8.0] - 2026-07-18

### Added

- **cli**: Rich console, help command, and doctor diagnostics (#143) (68f7bb2)

### Changed

- **release**: Docker build, publish, and sign to GHCR (#141) (0ecdad9)

## [0.7.0] - 2026-07-17

### Added

- **fs**: add atomic filesystem operations and backups (#133) (5aed22e)

## [0.6.0] - 2026-07-17

### Added

- **config**: add Dynaconf YAML config loader (#131) (cd8b957)

## [0.5.0] - 2026-07-17

### Added

- **cli**: add shared Click option decorators (#127) (e3f3335)

## [0.4.0] - 2026-07-17

### Added

- **media**: add extensible format registry (#132) (cc17f70)

## [0.3.0] - 2026-07-17

### Added

- **security**: add path validation and symlink protection (#129) (c10f198)

### Changed

- **arch**: add ARCHITECTURE.md module boundaries (#130) (260a728)
- **repo**: rewrite README with install, usage, and badges (#128) (b8c58d7)
- **maintenance**: add weekly GHCR image cleanup (#126) (ca3e4e9)

## [0.2.1] - 2026-07-17

### Changed

- add Cursor Cloud dev environment instructions (AGENTS.md) (#122) (fcf8e0d)
- **ci**: adopt canonical emoji check names (#121) (66be32e)
- **ci**: adopt lgtm-ci v0.52.3 and fix path-filtered required checks (#119) (25614d1)
- **renovate**: drop linting-tools group superseded by org preset (#118) (966636e)
- **renovate**: drop package rules redundant with org preset (#115) (ae71217)

### Fixed

- **release**: allow release-version-pr PyPI egress (#134) (137a730)
- **deps**: bump setuptools to 83.0.0 to clear OSV vulnerability (#124) (c428879)

## [0.2.0] - 2026-07-01

### Features

- **core**: add exception hierarchy with structured context (#110) (fbc8838)

## [0.1.0] - 2026-07-01

### Features

- **models**: add Pydantic domain models and StrEnum types (#108) (6a70e8c)

### Documentation

- **adr**: add ADR 0001 API-first platform CLI-first phasing (#107) (a9b7de1)

### Other Changes

- **repo**: remove org ruleset payloads from winnow (4f9a4a0)

## [0.0.3] - 2026-06-13

### Bug Fixes

- **ci**: install release smoke test wheel in isolated venv (#105) (2590135)

## [0.0.2] - 2026-06-13

### Fixed

- **ci**: wire Homebrew tap dispatch and package smoke test (#103) (9b1ae51)

## [0.0.1] - 2026-06-09

### Fixed

- **ci**: repair release and PR title workflow startup failures (#101) (b34f766)

### Other Changes

- **repo**: bootstrap winnow foundation and org compliance (#100) (c634b89)
- Initial commit (c64fed7)

### Previously Unreleased

- Initial project skeleton with CLI entry point, dev tooling, and CI workflows.
