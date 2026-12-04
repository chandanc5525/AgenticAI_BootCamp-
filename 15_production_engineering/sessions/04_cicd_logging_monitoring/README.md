# Session 04 — CI/CD Logging Monitoring

## Learning objectives
- Write JSON logs with request ids
- Expose Prometheus-style metrics
- Set up CI

## Key concepts
- Structured logs are searchable
- Track count, errors and latency per endpoint
- CI runs lint + tests on every push

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 15_production_engineering/sessions/04_cicd_logging_monitoring
python main.py
```

## Exercises
1. Add a p95 latency metric
2. Copy `ci_example.yml` to `.github/workflows/ci.yml`

## Assignment
- Add Grafana + Prometheus to the session 03 compose file.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
