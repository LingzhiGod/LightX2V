import hmac
import os

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

PUBLIC_PATHS = {
    "/",
    "/docs",
    "/docs/oauth2-redirect",
    "/health",
    "/openapi.json",
    "/redoc",
}


class ApiKeyMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, api_key: str | None = None):
        super().__init__(app)
        self.api_key = (
            os.environ.get("LIGHTX2V_API_KEY", "")
            if api_key is None
            else api_key
        )

    async def dispatch(self, request: Request, call_next):
        if not self.api_key or request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        supplied_key = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(supplied_key, self.api_key):
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
            )

        return await call_next(request)
