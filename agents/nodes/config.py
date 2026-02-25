import os
from datetime import time

DB_PATH = os.getenv("APPOINTMENTS_DB", "appointments.db")
TIMEZONE_LABEL = "AST"
WORK_START = time(9, 0)
WORK_END = time(17, 0)
