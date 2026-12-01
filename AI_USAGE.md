# AI usage

## Tools I used, and for what

I used an AI coding assistant to check edge cases in the PSI binning formula, refine the Egyptian PII regex and calendar validation in `nour/guards.py`, structure the FastAPI endpoint and fallback logic in `nour/service.py`, and generate a comprehensive unit test suite in `tests/test_comprehensive.py`.

## The PII cases my AI-written regex missed at first, and how I found them

First, naive `\d` patterns in Python and Pydantic match Arabic-Indic/Persian digits inconsistently when mixed with boundaries, and an unguarded `+2`/`002`/`2` prefix regex can still match an inner 11-digit mobile number inside a 12- or 13-digit run or after a stray `+` (`+01012345678`) unless explicit `(?<![0-9+])` and `(?![0-9])` lookarounds are enforced after translating only ASCII, Arabic-Indic, and Persian digits 1-to-1. I caught these by testing boundary counter-examples (like `1900-02-29` non-leap century year, `00 2 010...` spaces inside the prefix, mixed scripts, and 12/13-digit adjacent runs) while cross-checking the specification line by line.

## One sentence on what my service does when the model is down, written for a pharmacist

If the prediction model is unavailable or gives an unreliable number, the system automatically switches to our standard pharmacy stock rules so you still get a clear low, medium, or high shortage risk answer right away with a label showing it came from the backup rule.
