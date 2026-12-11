from __future__ import annotations

import asyncio
import json
import re
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

import httpx

from .config import Settings
from .security import safe_origin


class BackendError(Exception):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class BackendClient:
    def __init__(self, config: Settings):
        self.config = config
        self.semaphore = asyncio.Semaphore(8)

    async def _read_limited(self, response: httpx.Response) -> bytes:
        chunks: list[bytes] = []
        size = 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > self.config.max_response_bytes:
                raise BackendError("Backend response exceeds configured size limit", 502)
            chunks.append(chunk)
        return b"".join(chunks)

    async def openapi(self) -> dict[str, Any]:
        url = f"{self.config.backend_base_url}/openapi.json"
        async with httpx.AsyncClient(timeout=self.config.request_timeout_seconds,
                                     follow_redirects=False) as client:
            try:
                async with client.stream("GET", url) as response:
                    if 300 <= response.status_code < 400:
                        raise BackendError("Backend discovery redirects are disabled", 502)
                    response.raise_for_status()
                    content = await self._read_limited(response)
                document = json.loads(content)
                if not isinstance(document, dict) or not isinstance(document.get("paths"), dict):
                    raise BackendError("Backend OpenAPI document is invalid", 502)
                return document
            except BackendError:
                raise
            except (httpx.HTTPError, ValueError):
                raise BackendError("Backend OpenAPI discovery failed", 502) from None

    @staticmethod
    def operations(document: dict[str, Any]) -> list[dict[str, Any]]:
        result = []
        for path, methods in document.get("paths", {}).items():
            if not isinstance(methods, dict):
                continue
            for method, operation in methods.items():
                method = method.upper()
                if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
                    continue
                operation = operation if isinstance(operation, dict) else {}
                result.append({
                    "path": path, "method": method,
                    "operation_id": operation.get("operationId", f"{method.lower()}_{path}"),
                    "summary": operation.get("summary", ""),
                    "tags": operation.get("tags", []),
                    "parameters": operation.get("parameters", []),
                    "request_body": operation.get("requestBody", {}),
                    "responses": operation.get("responses", {}),
                })
        return result

    async def execute(
        self,
        *,
        method: str,
        path: str,
        query: dict[str, Any],
        headers: dict[str, str],
        body: Any,
        files: list[tuple[str, str, bytes, str]],
        openapi: dict[str, Any],
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        method = method.upper()
        operation_path = next((
            op["path"] for op in self.operations(openapi)
            if op["method"] == method and self._path_matches(op["path"], path)
        ), None)
        if operation_path is None:
            raise BackendError("Operation is not present in the discovered backend API", 404)
        if path.startswith("//") or "://" in path or "\\" in path:
            raise BackendError("Only discovered relative API paths are allowed", 400)
        url = urljoin(self.config.backend_base_url + "/", path.lstrip("/"))
        parsed = urlsplit(url)
        if safe_origin(url) not in self.config.backend_origins or parsed.username or parsed.password:
            raise BackendError("Backend target is outside the configured allowlist", 400)
        if sum(len(item[2]) for item in files) > self.config.max_upload_bytes:
            raise BackendError("Upload exceeds configured size limit", 413)

        # The portal identity cannot be replayed to the business service; only
        # explicitly entered safe headers (including backend Authorization) pass.
        blocked = {"host", "cookie", "proxy-authorization", "connection",
                   "content-length", "transfer-encoding"}
        blocked.update({self.config.identity_header, self.config.role_header})
        request_headers = {
            key: value for key, value in headers.items()
            if key.lower() not in blocked and len(key) <= 100 and len(value) <= 2000
        }
        kwargs: dict[str, Any] = {"params": query, "headers": request_headers}
        if files:
            kwargs["files"] = [(name, (filename, content, content_type))
                               for name, filename, content, content_type in files]
            if isinstance(body, dict):
                kwargs["data"] = {k: str(v) for k, v in body.items() if not isinstance(v, (dict, list))}
        elif body is not None:
            kwargs["json"] = body
        async with self.semaphore:
            async with httpx.AsyncClient(
                timeout=timeout_seconds or self.config.request_timeout_seconds,
                follow_redirects=False,
                max_redirects=0,
            ) as client:
                try:
                    async with client.stream(method, url, **kwargs) as response:
                        if 300 <= response.status_code < 400:
                            raise BackendError("Backend redirects are not followed", 502)
                        status_code = response.status_code
                        content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
                        response_headers = {
                            key: response.headers[key]
                            for key in ("content-type", "content-disposition", "cache-control", "etag", "x-request-id")
                            if key in response.headers
                        }
                        content = await self._read_limited(response)
                except BackendError:
                    raise
                except httpx.TimeoutException:
                    raise BackendError("Backend request timed out", 504) from None
                except httpx.HTTPError:
                    raise BackendError("Backend request failed", 502) from None
        if "json" in content_type:
            try:
                result: Any = json.loads(content)
            except ValueError:
                result = content.decode("utf-8", errors="replace")
        else:
            result = content.decode("utf-8", errors="replace")
        return {
            "status": status_code,
            "content_type": content_type,
            "headers": response_headers,
            "bytes": len(content),
            "data": result,
        }

    @staticmethod
    def _path_matches(template: str, actual: str) -> bool:
        if actual.startswith("//") or "://" in actual or "\\" in actual:
            return False
        try:
            decoded = unquote(actual, errors="strict")
        except UnicodeDecodeError:
            return False
        if "\\" in decoded or "\x00" in decoded or any(
            segment in {".", ".."} for segment in decoded.split("/")
        ):
            return False
        expression = re.escape(template)
        expression = re.sub(r"\\\{[^{}]+\\\}", r"[^/]+", expression)
        return re.fullmatch(expression, decoded) is not None
