
from getpass import getpass

from sqlalchemy import select

from app import create_app
from app.extensions import db
from app.models import User


app = create_app()


def create_admin():

    print("\n=== MIMIC Diabetes System: Admin Setup ===\n")

    full_name = input("Admin full name: ").strip()
    email = input("Admin email: ").strip().lower()

    if not full_name or not email:
        print("Name and email are required.")
        return

    with app.app_context():

        existing_user = db.session.scalar(
            select(User).where(User.email == email)
        )

        if existing_user:
            print("An account with this email already exists.")
            return

        password = getpass("Enter admin password: ")
        confirm_password = getpass("Confirm admin password: ")

        if len(password) < 12:
            print("Password must contain at least 12 characters.")
            return

        if password != confirm_password:
            print("Passwords do not match.")
            return

        admin = User(
            full_name=full_name,
            email=email,
            role="admin",
            account_status="active"
        )

        admin.set_password(password)

        try:
            db.session.add(admin)
            db.session.commit()

            print("\nAdmin account created successfully!")
            print("Email:", email)

        except Exception as error:
            db.session.rollback()
            print("Admin creation failed:", error)


if __name__ == "__main__":
    create_admin()
