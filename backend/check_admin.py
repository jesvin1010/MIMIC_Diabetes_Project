
from getpass import getpass

from sqlalchemy import select

from app import create_app
from app.extensions import db
from app.models import User

app = create_app()

with app.app_context():

    print("\n=== Admin Account Check ===\n")

    email = input("Enter admin email: ").strip().lower()
    password = getpass("Enter admin password: ")

    user = db.session.scalar(
        select(User).where(User.email == email)
    )

    if user is None:
        print("\nRESULT: Admin account NOT FOUND.")
    else:
        print("\nAccount found!")
        print("Name:", user.full_name)
        print("Email:", user.email)
        print("Role:", user.role)
        print("Status:", user.account_status)

        print(
            "Password matches:",
            user.check_password(password)
        )
