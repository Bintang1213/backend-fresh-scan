from flask import jsonify
from werkzeug.exceptions import HTTPException


MESSAGES = {
    400: "Permintaan tidak valid.",
    404: "Data tidak ditemukan.",
    405: "Metode tidak didukung untuk endpoint ini.",
    413: "Ukuran foto terlalu besar.",
    500: "Terjadi kesalahan pada server.",
}


class ApiError(Exception):
    """Raise from a route to return {"status": "error", "message": ...} with a status code."""

    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def error_response(message, status_code):
    return jsonify({"status": "error", "message": message}), status_code


def register_error_handlers(app):
    @app.errorhandler(ApiError)
    def handle_api_error(error):
        return error_response(error.message, error.status_code)

    @app.errorhandler(HTTPException)
    def handle_http_error(error):
        code = error.code or 500
        return error_response(MESSAGES.get(code, error.description), code)

    @app.errorhandler(Exception)
    def handle_unexpected_error(error):
        app.logger.exception("Unhandled error", exc_info=error)
        return error_response(MESSAGES[500], 500)
