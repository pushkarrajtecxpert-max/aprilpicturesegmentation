
import pyodbc
from azure.storage.blob import BlobServiceClient

server = "tecxpertsqldb-ci-b.database.windows.net"
database = "TPM"
username = "tpm_client"
password = "Tecxpert@123.!"chr

SQL_CONN_STR = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=tecxpertsqldb-ci-b.database.windows.net;"
    "DATABASE=TPM;"
    "UID=tpm_client;"
    "PWD=Tecxpert@123.!;"
    "Encrypt=yes;"
    "TrustServerCertificate=no;"
    "Connection Timeout=10;"
)
try:
    conn = pyodbc.connect(SQL_CONN_STR)

    print("Azure SQL Connected Successfully!")

    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            @@SERVERNAME AS ServerName,
            DB_NAME() AS DatabaseName,
            GETDATE() AS ConnectionTime
    """)

    print(cursor.fetchone())

    conn.close()

except pyodbc.Error as e:
    print("Connection failed:", e)
