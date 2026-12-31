# AWS bootstrap

Terraform for two permanent S3 buckets in `eu-west-1`:

- `odds-scheduler-terraform-state` holds the Terraform state of the [AWS collector](../../collector/), which locks it with an S3 lock file (`use_lockfile`).
- `odds-models-685946576110` holds old EPL model files. No code reads or writes it.

Both are versioned, encrypted, closed to public access and protected with `prevent_destroy`.

This directory's own state is `terraform.tfstate`, committed here because the state bucket cannot hold the state that creates it. It contains resource names and no secrets.

## Change a bucket

```bash
terraform init
terraform plan
terraform apply
```

Commit the updated `terraform.tfstate` with the change.
