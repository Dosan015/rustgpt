#!/usr/bin/env python3
"""Prints a presigned S3 URL, so a Colab VM can read or write one object without our keys.

    python3 scripts/s3presign.py GET|PUT BUCKET KEY SECONDS

Keys and endpoint come from ~/.aws (credentials, and endpoint_url in config: the ps.kz object
storage). Uses botocore, or the copy aws CLI v1 ships inside awscli (Termux). The URL is good for
that one object and method only, until it expires (SigV4: at most 7 days).
"""
import sys

try:
    from botocore.config import Config
    from botocore.session import get_session
except ImportError:
    from awscli.botocore.config import Config
    from awscli.botocore.session import get_session

OPERATIONS = {"GET": "get_object", "PUT": "put_object"}


def main():
    if len(sys.argv) != 5 or sys.argv[1] not in OPERATIONS:
        sys.exit(__doc__)
    method, bucket, key, seconds = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    session = get_session()
    client = session.create_client(
        "s3",
        endpoint_url=session.get_scoped_config().get("endpoint_url"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    print(client.generate_presigned_url(
        OPERATIONS[method], Params={"Bucket": bucket, "Key": key}, ExpiresIn=seconds))


if __name__ == "__main__":
    main()
