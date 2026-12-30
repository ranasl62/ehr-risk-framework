import { resolveApiUrl } from './resolve-api-url';

describe('resolveApiUrl', () => {
  it('returns trimmed fallback when build endpoint empty', () => {
    expect(resolveApiUrl('')).toBe('');
    expect(resolveApiUrl('  /api/  ')).toBe('/api');
  });

  it('prefers build endpoint when provided', () => {
    expect(resolveApiUrl('', 'https://api.example.com/')).toBe('https://api.example.com');
  });

  it('uses the hosted API on the public demo host', () => {
    expect(resolveApiUrl('', '', 'ehr-risk-framework.larucare.com')).toBe(
      'https://ehr-api.larucare.com',
    );
  });
});
