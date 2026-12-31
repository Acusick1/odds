# GitHub Actions workflows

- **[test.yml](test.yml)** checks declared dependencies and runs the unit and integration tests on every pushed branch except main.
- **[lint.yml](lint.yml)** runs every pre-commit hook and checks the AWS collector's Terraform on every pushed branch except main.
- **[live-api.yml](live-api.yml)** runs the tests that call third-party APIs, weekly.

Each can also be run by hand. No workflow deploys: production is deployed by `deploy.sh` on the production host. Details are on [CI/CD workflows](../../wiki/operations/ci-cd-workflows.md).
