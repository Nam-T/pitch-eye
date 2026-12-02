# Git rules

- Commit message theo [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):
  `<type>(<scope>): <description>`
  - type: `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `style`, `revert`
  - scope nên là tên module: `ingest`, `calibration`, `detection`, `tracking`, `analytics`, `viz`
  - description viết thường, thể mệnh lệnh, không dấu chấm cuối
  - breaking change: thêm `!` sau type/scope hoặc footer `BREAKING CHANGE:`
