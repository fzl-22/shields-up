#!/usr/bin/env python3
"""Scopes BigQuery dataset and table IAM for the MCP Toolbox service account.

Applies least-privilege table-level access via GoogleSQL DCL:
- Dataset ``harden_retail``: no dataset-wide data roles.
- ``sales`` and ``customers``: ``roles/bigquery.dataViewer`` (read-only).
- ``support_notes``: ``roles/bigquery.dataEditor`` (read + parameterized INSERT).
- ``audit_ledger``: no access at all.
"""

from __future__ import annotations

import argparse
import os

from google.api_core import exceptions as gcp_exceptions
from google.cloud import bigquery

DATASET_ID = "harden_retail"


def scope_iam(project: str, location: str, service_account: str) -> None:
    client = bigquery.Client(project=project)
    member = f"serviceAccount:{service_account}"

    revoke_statements = [
        (
            "REVOKE `roles/bigquery.dataViewer`, `roles/bigquery.dataEditor`, "
            "`roles/bigquery.dataOwner` "
            f'ON SCHEMA `{project}`.{DATASET_ID} FROM "{member}"'
        ),
        (
            "REVOKE `roles/bigquery.dataViewer`, `roles/bigquery.dataEditor`, "
            "`roles/bigquery.dataOwner` "
            f'ON TABLE `{project}`.{DATASET_ID}.audit_ledger FROM "{member}"'
        ),
        (
            "REVOKE `roles/bigquery.dataEditor`, `roles/bigquery.dataOwner` "
            f'ON TABLE `{project}`.{DATASET_ID}.sales FROM "{member}"'
        ),
        (
            "REVOKE `roles/bigquery.dataEditor`, `roles/bigquery.dataOwner` "
            f'ON TABLE `{project}`.{DATASET_ID}.customers FROM "{member}"'
        ),
        (
            "REVOKE `roles/bigquery.dataOwner` "
            f'ON TABLE `{project}`.{DATASET_ID}.support_notes FROM "{member}"'
        ),
    ]

    grant_statements = [
        (
            "GRANT `roles/bigquery.dataViewer` "
            f'ON TABLE `{project}`.{DATASET_ID}.sales TO "{member}"'
        ),
        (
            "GRANT `roles/bigquery.dataViewer` "
            f'ON TABLE `{project}`.{DATASET_ID}.customers TO "{member}"'
        ),
        (
            "GRANT `roles/bigquery.dataEditor` "
            f'ON TABLE `{project}`.{DATASET_ID}.support_notes TO "{member}"'
        ),
    ]

    for sql in revoke_statements:
        try:
            client.query(sql, location=location).result()
        except gcp_exceptions.BadRequest:
            # Ignore when none of the revoked roles were present on the resource.
            pass

    for sql in grant_statements:
        client.query(sql, location=location).result()

    print(
        f"Scoped least-privilege table IAM on {project}.{DATASET_ID} for {member}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT")
    )
    parser.add_argument(
        "--location",
        default=os.environ.get("BIGQUERY_LOCATION", "us-central1"),
    )
    parser.add_argument("--service-account", required=True)
    args = parser.parse_args()
    if not args.project:
        parser.error("--project or GOOGLE_CLOUD_PROJECT is required")
    scope_iam(args.project, args.location, args.service_account)
