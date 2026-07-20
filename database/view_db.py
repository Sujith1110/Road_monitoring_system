import sqlite3
import os

# Resolve the database path relative to this script's folder
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
db_path = os.path.join(root_dir, 'driver_monitor.db')
print('Using database:', db_path)
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# View all users
print("=== USERS ===")
cursor.execute('SELECT * FROM users')
for row in cursor.fetchall():
    print(row)

print("\n=== ALERTS ===")
cursor.execute('SELECT * FROM alerts ORDER BY timestamp DESC LIMIT 5')
for row in cursor.fetchall():
    print(row)

print("\n=== EMERGENCY CONTACTS ===")
cursor.execute('SELECT * FROM emergency_contacts')
for row in cursor.fetchall():
    print(row)

conn.close()