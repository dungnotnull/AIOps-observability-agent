# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 1.0.x   | ✅ |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub Issues.**

Instead, please report them via:

1. **GitHub Security Advisories** — use the [Private Vulnerability Reporting](https://github.com/coroot-enhanced/coroot-enhanced/security/advisories/new) feature
2. **Email** — send details to the maintainers (see repository metadata for contact info)

### What to Include

- Description of the vulnerability
- Affected component(s) and version(s)
- Steps to reproduce
- Potential impact
- Suggested fix (if available)

### Response Timeline

- **Acknowledgment**: within 48 hours
- **Initial assessment**: within 5 business days
- **Fix timeline**: depends on severity
  - **Critical**: patch release within 72 hours
  - **High**: patch release within 7 days
  - **Medium/Low**: next scheduled release

## Security Best Practices for Deployment

- **Never commit .env files** — use .env.example as a template
- **Restrict API key permissions** — use scoped keys with minimum required access
- **Enable TLS** in production — add reverse proxy (nginx/traefik) with HTTPS
- **Network isolation** — run the agent on an internal network; do not expose port 8765 publicly
- **Rotate LLM API keys** regularly
- **Keep dependencies updated** — run pip audit periodically
- **Review model downloads** — HuggingFace models are cached in ./models/; verify model provenance

## Known Security Considerations

- The agent makes outbound calls to LLM APIs (Anthropic, OpenAI) — incident context including service names and metrics may be sent to these providers
- For privacy-sensitive deployments, use Ollama (offline mode) which runs locally
- SQLite database (data/memory.db) stores incident data locally — ensure file permissions are restricted
- The Coroot API key is passed via environment variable — never log or expose this value
