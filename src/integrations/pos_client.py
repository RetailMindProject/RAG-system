"""
POS API Client for live product data integration.
Handles product search, details, and availability queries.
"""
import httpx
import logging
import asyncio
from typing import Dict, Optional, List, Any
from time import time


class PosApiError(Exception):
    """Custom exception for POS API errors"""
    pass


class PosClient:
    """Client for interacting with POS system APIs"""
    
    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: float = 5.0):
        """
        Initialize POS client.
        
        Args:
            base_url: Base URL of POS API (e.g., "http://localhost:8081" or "https://pos.example.com")
            api_key: Optional API key for authentication
            timeout: Request timeout in seconds (default: 5.0)
        """
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)
        self._client = None
        
        # Log initialization for debugging
        if self.api_key:
            self.logger.info(f"POS client initialized with base_url: {self.base_url}, timeout: {self.timeout}s, API key: {'*' * min(len(self.api_key), 8)}")
        else:
            self.logger.warning(f"POS client initialized WITHOUT API key. If POS backend requires authentication, requests will fail with 403 Forbidden. Set POS_API_KEY in .env file.")
            self.logger.info(f"POS client initialized with base_url: {self.base_url}, timeout: {self.timeout}s")
    
    async def __aenter__(self):
        """Async context manager entry"""
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            headers=self._get_headers()
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self._client:
            await self._client.aclose()
            self._client = None
    
    def _get_client(self) -> httpx.AsyncClient:
        """Get or create async client"""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout
            )
        return self._client
    
    async def close(self):
        """Close the async client"""
        if self._client:
            await self._client.aclose()
            self._client = None
    
    def _get_headers(self) -> Dict[str, str]:
        """Get request headers including API key if configured"""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers
    
    def _handle_http_error(self, e: httpx.HTTPStatusError) -> None:
        """Handle HTTP errors with helpful messages for common issues"""
        status_code = e.response.status_code
        self.logger.error(f"POS API HTTP error {status_code}: {e}")
        
        # Provide helpful error message for 403 Forbidden
        if status_code == 403:
            if not self.api_key:
                error_msg = "POS API returned 403 Forbidden. Authentication required. Please set POS_API_KEY in your .env file."
            else:
                error_msg = f"POS API returned 403 Forbidden. API key may be invalid or Spring Security is blocking the request. Check POS_API_KEY in .env and Spring Security configuration on POS backend."
            self.logger.error(error_msg)
            raise PosApiError(error_msg)
        
        raise PosApiError(f"POS API error: HTTP {status_code}")
    
    def _normalize_product(self, product: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize product object to POS v2 format.
        Returns exactly: { id, name, price, available }
        
        Note: POS v2 contract guarantees:
        - No currency field exists
        - No active/status fields exist
        - Inactive products are excluded by POS (return 404)
        """
        normalized = {
            "id": str(product.get("id", "")),
            "name": str(product.get("name", "")),
            "price": float(product.get("price", 0.0)),
            "available": bool(product.get("available", False))
        }
        return normalized

    async def _maybe_await(self, value):
        if asyncio.iscoroutine(value):
            return await value
        return value
    
    async def search_products(self, query: str, limit: int = 10, trace_id: str = "unknown") -> Dict[str, Any]:
        """
        Search for products (async) - POS v2 contract.
        
        Args:
            query: Search query string
            limit: Maximum number of results (default: 10)
        
        Returns:
            Dict with 'items' (list of normalized products) and 'total' (int)
            Products have exactly: {id, name, price, available}
            POS v2: Inactive products are excluded by POS (not in response)
        
        Raises:
            PosApiError: On network errors, timeouts, or API errors
        """
        # Input safety: empty/blank query returns empty result without calling POS
        if not query or not query.strip():
            self.logger.info("Empty query provided, returning empty result")
            return {"items": [], "total": 0}
        
        # Ensure query is a string and not None
        query_str = str(query).strip() if query is not None else ""
        if not query_str:
            self.logger.warning("Query is None or empty after conversion, returning empty result")
            return {"items": [], "total": 0}
        
        start_time = time()
        url = f"{self.base_url}/api/public/products/search"
        params = {"query": query_str, "limit": limit}
        client = self._get_client()
        
        from helpers.debug_http import safe_url, safe_body_preview
        
        try:
            self.logger.info(f"[TRACE {trace_id}] POS_CALL_START method=GET url={safe_url(url)} params={params} timeout={self.timeout}s")
            # Ensure params are properly formatted - httpx should handle this, but log the actual URL
            response = await client.get(url, params=params, headers=self._get_headers())
            # Log the actual request URL to verify parameters are included
            request_url = str(response.request.url)
            latency_ms = (time() - start_time) * 1000
            self.logger.info(f"[TRACE {trace_id}] POS_CALL_SUCCESS status={response.status_code} latency_ms={latency_ms:.1f} url={safe_url(request_url)}")
            if "query=" not in request_url:
                self.logger.error(f"[TRACE {trace_id}] POS_WARNING query_param_missing url={safe_url(request_url)} params={params}")
            
            await self._maybe_await(response.raise_for_status())
            data = await self._maybe_await(response.json())
            
            # Normalize products (POS v2 guarantees only active products in response)
            items = data.get("items", [])
            normalized_items = [self._normalize_product(p) for p in items]
            
            result = {
                "items": normalized_items,
                "total": int(data.get("total", len(normalized_items)))
            }
            
            self.logger.info(f"[TRACE {trace_id}] POS_RESULT total={result['total']} items_count={len(normalized_items)}")
            return result
            
        except httpx.TimeoutException as e:
            latency_ms = (time() - start_time) * 1000
            self.logger.error(f"[TRACE {trace_id}] POS_FAIL kind=timeout url={safe_url(url)} timeout={self.timeout}s elapsed_ms={latency_ms:.1f} error='{str(e)[:200]}'")
            raise PosApiError(f"POS API request timed out after {self.timeout}s")
        except httpx.ConnectError as e:
            error_detail = str(e)
            latency_ms = (time() - start_time) * 1000
            self.logger.error(f"[TRACE {trace_id}] POS_FAIL kind=connect_error url={safe_url(url)} base_url={self.base_url} elapsed_ms={latency_ms:.1f} error='{error_detail[:200]}'")
            raise PosApiError(f"Failed to connect to POS API at {self.base_url}. Please verify the POS backend is running and accessible.")
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            latency_ms = (time() - start_time) * 1000
            body_preview = ""
            try:
                body_text = e.response.text
                body_preview = safe_body_preview(body_text, limit=500)
            except:
                pass
            
            # Handle 500 errors that might indicate missing parameters
            if status_code == 500:
                try:
                    error_body = e.response.json()
                    error_msg = error_body.get("message", str(e))
                    if "parameter" in error_msg.lower() and ("not present" in error_msg.lower() or "missing" in error_msg.lower()):
                        self.logger.error(f"[TRACE {trace_id}] POS_FAIL status=500 kind=missing_parameter url={safe_url(url)} params={params} body_preview='{body_preview[:200]}'")
                        raise PosApiError(f"POS API error: Missing required parameter. Sent query='{query}' (type: {type(query).__name__}). Check POS backend configuration.")
                except Exception:
                    pass
            
            # Log detailed HTTP error
            self.logger.error(f"[TRACE {trace_id}] POS_FAIL status={status_code} url={safe_url(url)} elapsed_ms={latency_ms:.1f} body_preview='{body_preview[:200]}'")
            self._handle_http_error(e)
        except Exception as e:
            latency_ms = (time() - start_time) * 1000
            error_type = type(e).__name__
            self.logger.exception(f"[TRACE {trace_id}] POS_FAIL kind=unexpected error_type={error_type} url={safe_url(url)} elapsed_ms={latency_ms:.1f} error='{str(e)[:200]}'")
            raise PosApiError("Unexpected error occurred")
    
    async def get_product(self, product_id: str | int) -> Optional[Dict[str, Any]]:
        """
        Get product details by ID (async) - POS v2 contract.
        
        Args:
            product_id: Product ID
        
        Returns:
            Normalized product dict with {id, name, price, available}, or None if not found (404)
            POS v2: 404 means product not found or inactive (both treated as not found)
        
        Raises:
            PosApiError: On network errors, timeouts, or non-404 API errors
        """
        start_time = time()
        url = f"{self.base_url}/api/public/products/{product_id}"
        client = self._get_client()
        
        try:
            self.logger.info(f"Fetching POS product: id={product_id}")
            response = await client.get(url, headers=self._get_headers())
            latency_ms = (time() - start_time) * 1000
            self.logger.info(f"POS get_product completed in {latency_ms:.1f}ms, status={response.status_code}")
            
            if response.status_code == 404:
                self.logger.warning(f"Product not found: id={product_id}")
                return None
            
            await self._maybe_await(response.raise_for_status())
            data = await self._maybe_await(response.json())
            normalized = self._normalize_product(data)
            
            self.logger.info(f"Product retrieved: {normalized['name']}")
            return normalized
            
        except httpx.TimeoutException:
            self.logger.error(f"POS API timeout after {self.timeout}s for product: {product_id}")
            raise PosApiError(f"POS API request timed out after {self.timeout}s")
        except httpx.ConnectError as e:
            error_detail = str(e)
            self.logger.error(f"POS API connection error: {error_detail}")
            self.logger.error(f"Attempted URL: {url}, Base URL: {self.base_url}")
            raise PosApiError(f"Failed to connect to POS API at {self.base_url}. Please verify the POS backend is running and accessible.")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            self._handle_http_error(e)
        except Exception as e:
            self.logger.exception(f"Unexpected error in POS get_product: {e}")
            raise PosApiError("Unexpected error occurred")
    
    async def introspect_token(self, bearer_token: str, trace_id: str = "unknown") -> Dict[str, Any]:
        """
        Introspect JWT token via POS backend.
        
        Args:
            bearer_token: JWT token string (without "Bearer " prefix)
            trace_id: Trace ID for logging
        
        Returns:
            Dict with:
            - valid: bool
            - userId: int (if valid)
            - email: str (if valid)
            - role: str (if valid, must be "CUSTOMER")
            - firstName: str (if valid)
            - lastName: str (if valid)
            - expiresAt: str (if valid)
        
        Raises:
            PosApiError: On network errors
        """
        if not bearer_token or not isinstance(bearer_token, str):
            self.logger.warning(f"[TRACE {trace_id}] INTROSPECT_INVALID_TOKEN token_empty_or_invalid")
            return {"valid": False}
        
        start_time = time()
        url = f"{self.base_url}/api/public/auth/introspect"
        client = self._get_client()
        
        from helpers.debug_http import safe_url
        
        headers = self._get_headers()
        headers["Authorization"] = f"Bearer {bearer_token}"
        
        try:
            self.logger.info(f"[TRACE {trace_id}] INTROSPECT_START url={safe_url(url)}")
            response = await client.get(url, headers=headers)
            latency_ms = (time() - start_time) * 1000
            self.logger.info(f"[TRACE {trace_id}] INTROSPECT_SUCCESS status={response.status_code} latency_ms={latency_ms:.1f}")
            
            if response.status_code == 401 or response.status_code == 403:
                # Invalid token
                self.logger.warning(f"[TRACE {trace_id}] INTROSPECT_INVALID status={response.status_code}")
                return {"valid": False}
            
            await self._maybe_await(response.raise_for_status())
            data = await self._maybe_await(response.json())
            
            # Validate response structure
            if not isinstance(data, dict):
                self.logger.error(f"[TRACE {trace_id}] INTROSPECT_INVALID_RESPONSE not_dict")
                return {"valid": False}
            
            valid = data.get("valid", False)
            if valid:
                self.logger.info(f"[TRACE {trace_id}] INTROSPECT_VALID userId={data.get('userId')} role={data.get('role')}")
            else:
                self.logger.info(f"[TRACE {trace_id}] INTROSPECT_INVALID reason={data.get('reason', 'unknown')}")
            
            return data
            
        except httpx.TimeoutException:
            latency_ms = (time() - start_time) * 1000
            self.logger.error(f"[TRACE {trace_id}] INTROSPECT_FAIL kind=timeout url={safe_url(url)} elapsed_ms={latency_ms:.1f}")
            raise PosApiError(f"POS API request timed out after {self.timeout}s")
        except httpx.ConnectError as e:
            error_detail = str(e)
            latency_ms = (time() - start_time) * 1000
            self.logger.error(f"[TRACE {trace_id}] INTROSPECT_FAIL kind=connect_error url={safe_url(url)} elapsed_ms={latency_ms:.1f} error='{error_detail[:200]}'")
            raise PosApiError(f"Failed to connect to POS API at {self.base_url}. Please verify the POS backend is running and accessible.")
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            latency_ms = (time() - start_time) * 1000
            
            if status_code == 401 or status_code == 403:
                # Invalid token - return valid=false
                self.logger.warning(f"[TRACE {trace_id}] INTROSPECT_INVALID status={status_code}")
                return {"valid": False}
            
            # Other HTTP errors
            body_preview = ""
            try:
                body_text = e.response.text
                from helpers.debug_http import safe_body_preview
                body_preview = safe_body_preview(body_text, limit=500)
            except:
                pass
            
            self.logger.error(f"[TRACE {trace_id}] INTROSPECT_FAIL status={status_code} url={safe_url(url)} elapsed_ms={latency_ms:.1f} body_preview='{body_preview[:200]}'")
            raise PosApiError(f"POS API error: HTTP {status_code}")
        except Exception as e:
            latency_ms = (time() - start_time) * 1000
            error_type = type(e).__name__
            self.logger.exception(f"[TRACE {trace_id}] INTROSPECT_FAIL kind=unexpected error_type={error_type} url={safe_url(url)} elapsed_ms={latency_ms:.1f} error='{str(e)[:200]}'")
            raise PosApiError("Unexpected error occurred during token introspection")
    
    async def get_availability(self, product_id: str | int) -> Dict[str, Any]:
        """
        Get product availability (async) - POS v2 contract.
        
        Args:
            product_id: Product ID
        
        Returns:
            Dict with 'id' (str) and 'available' (bool).
            If product not found (404), returns {id: str(product_id), available: False}
            POS v2: 404 means product not found or inactive (both treated as unavailable)
        
        Raises:
            PosApiError: On network errors, timeouts, or non-404 API errors
        """
        start_time = time()
        url = f"{self.base_url}/api/public/products/{product_id}/availability"
        client = self._get_client()
        
        try:
            self.logger.info(f"Checking POS availability: id={product_id}")
            response = await client.get(url, headers=self._get_headers())
            latency_ms = (time() - start_time) * 1000
            self.logger.info(f"POS availability check completed in {latency_ms:.1f}ms, status={response.status_code}")
            
            if response.status_code == 404:
                self.logger.warning(f"Product not found for availability: id={product_id}")
                return {"id": str(product_id), "available": False}
            
            await self._maybe_await(response.raise_for_status())
            data = await self._maybe_await(response.json())
            
            result = {
                "id": str(data.get("id", product_id)),
                "available": bool(data.get("available", False))
            }
            
            self.logger.info(f"Availability: {result['id']} = {result['available']}")
            return result
            
        except httpx.TimeoutException:
            self.logger.error(f"POS API timeout after {self.timeout}s for availability: {product_id}")
            raise PosApiError(f"POS API request timed out after {self.timeout}s")
        except httpx.ConnectError as e:
            error_detail = str(e)
            self.logger.error(f"POS API connection error: {error_detail}")
            self.logger.error(f"Attempted URL: {url}, Base URL: {self.base_url}")
            raise PosApiError(f"Failed to connect to POS API at {self.base_url}. Please verify the POS backend is running and accessible.")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return {"id": str(product_id), "available": False}
            self._handle_http_error(e)
        except Exception as e:
            self.logger.exception(f"Unexpected error in POS availability: {e}")
            raise PosApiError("Unexpected error occurred")
    
    async def suggestions(self, query: str, limit: int = 5) -> Dict[str, Any]:
        """
        Get product suggestions (optional endpoint, async).
        
        Args:
            query: Search query string
            limit: Maximum number of suggestions (default: 5)
        
        Returns:
            Dict with suggestions (format depends on API)
        
        Raises:
            PosApiError: On network errors, timeouts, or API errors
        """
        start_time = time()
        url = f"{self.base_url}/api/public/products/suggestions"
        params = {"query": query, "limit": limit}
        client = self._get_client()
        
        try:
            self.logger.info(f"Getting POS suggestions: query='{query}', limit={limit}")
            response = await client.get(url, params=params, headers=self._get_headers())
            latency_ms = (time() - start_time) * 1000
            self.logger.info(f"POS suggestions completed in {latency_ms:.1f}ms, status={response.status_code}")
            
            await self._maybe_await(response.raise_for_status())
            return await self._maybe_await(response.json())
            
        except httpx.TimeoutException:
            self.logger.error(f"POS API timeout after {self.timeout}s for suggestions: {query}")
            raise PosApiError(f"POS API request timed out after {self.timeout}s")
        except httpx.ConnectError as e:
            error_detail = str(e)
            self.logger.error(f"POS API connection error: {error_detail}")
            self.logger.error(f"Attempted URL: {url}, Base URL: {self.base_url}")
            raise PosApiError(f"Failed to connect to POS API at {self.base_url}. Please verify the POS backend is running and accessible.")
        except httpx.HTTPStatusError as e:
            self._handle_http_error(e)
        except Exception as e:
            self.logger.exception(f"Unexpected error in POS suggestions: {e}")
            raise PosApiError("Unexpected error occurred")

