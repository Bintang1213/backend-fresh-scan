import os

from app import create_app


app = create_app()


if __name__ == "__main__":
    # 0.0.0.0 so a phone on the same Wi-Fi can reach http://<laptop-ip>:5000
    app.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG") == "1",
    )
