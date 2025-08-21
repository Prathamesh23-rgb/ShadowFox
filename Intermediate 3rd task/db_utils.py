import sqlite3

def init_db():
    conn = sqlite3.connect('loan_applications.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            gender INTEGER,
            married INTEGER,
            dependents INTEGER,
            education INTEGER,
            self_employed INTEGER,
            applicant_income REAL,
            coapplicant_income REAL,
            loan_amount REAL,
            loan_term REAL,
            credit_history INTEGER,
            property_area INTEGER,
            prediction INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    return conn
