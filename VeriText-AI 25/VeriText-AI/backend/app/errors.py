"""Application-specific exceptions. Each carries an HTTP status and a stable
machine-readable code so the frontend can show meaningful messages."""


class VeriTextError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InputError(VeriTextError):
    status_code = 400
    code = "invalid_input"


class FileTooLargeError(VeriTextError):
    status_code = 413
    code = "file_too_large"


class UnsupportedFileError(VeriTextError):
    status_code = 415
    code = "unsupported_file"


class FileProcessingError(VeriTextError):
    status_code = 422
    code = "file_processing_error"


class ModelUnavailableError(VeriTextError):
    status_code = 503
    code = "model_unavailable"


class NotFoundError(VeriTextError):
    status_code = 404
    code = "not_found"
