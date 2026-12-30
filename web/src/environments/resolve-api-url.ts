import { BUILD_API_ENDPOINT } from './api-endpoint.generated';

/**
 * Resolve the API base URL.
 * Prefer build-time ``API_ENDPOINT`` (baked into ``BUILD_API_ENDPOINT``);
 * otherwise use ``fallback`` (typically ``environment.apiUrl``, often '').
 * Empty string keeps same-origin calls for Docker nginx / ``ng serve`` proxy.
 */
const HOSTED_DEMO_HOST = 'ehr-risk-framework.larucare.com';
const HOSTED_DEMO_API = 'https://ehr-api.larucare.com';

export function resolveApiUrl(
  fallback = '',
  buildEndpoint: string = BUILD_API_ENDPOINT,
  hostname: string | undefined = typeof location === 'undefined' ? undefined : location.hostname,
): string {
  const fromBuild = (buildEndpoint || '').trim().replace(/\/+$/, '');
  if (fromBuild) {
    return fromBuild;
  }
  // Split hosted demo: UI and API are separate hosts. Local Compose stays same-origin.
  if ((hostname || '').trim() === HOSTED_DEMO_HOST) {
    return HOSTED_DEMO_API;
  }
  return (fallback || '').trim().replace(/\/+$/, '');
}
