import os
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pymysql
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

database_url = urlsplit(os.environ["DATABASE_URL"])
if database_url.scheme != "mysql" or not database_url.hostname:
    raise ValueError("DATABASE_URL must be a MySQL connection URL.")

ca_path = Path(os.environ["TIDB_CA_PATH"])
if not ca_path.is_absolute():
    ca_path = PROJECT_ROOT / ca_path
if not ca_path.is_file():
    raise FileNotFoundError(f"TiDB CA certificate not found: {ca_path}")

connection = pymysql.connect(
    host=database_url.hostname,
    port=database_url.port or 3306,
    user=unquote(database_url.username or ""),
    password=unquote(database_url.password or ""),
    database=database_url.path.lstrip("/"),
    ssl={"ca": str(ca_path)},
    ssl_verify_cert=True,
    ssl_verify_identity=True,
    connect_timeout=15,
)

try:
    with connection.cursor() as cursor:
        cursor.execute("SELECT VERSION()")
        print("TLS-verified TiDB connection successful.")
        print("Database version:", cursor.fetchone())
finally:
    connection.close()