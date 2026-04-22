# Data Release Strategy

This repository is intended to open-source the model implementation, not every manuscript asset.

## Public release principle

The GitHub release should be centered on a single minimal runnable sample package.

This keeps the public codebase:

- lightweight
- easy to understand
- easy to execute
- aligned with the model contribution of the paper

## Bundled sample dataset

The repository may include a bundled synthetic audio subset for smoke testing.

This bundled subset should:

- be clearly marked as synthetic
- stay compact enough for GitHub distribution
- remain balanced across the three triage classes
- never be described as the source of any manuscript result

## Recommended public-data subset

Recommended source:

- a small patient-level subset drawn from the Chest-wall lung sound dataset

Recommended subset size:

- 24 subjects per class
- 72 subjects total for the three-class triage task
- 1 recording per subject

Recommended label space:

- `Healthy`
- `COPD`
- `Other abnormal respiratory disease`

Recommended use:

- README quickstart
- smoke testing
- minimal training and inference examples

## Why not release the full paper workflow as default

The manuscript evaluates:

- pooled internal validation across three public datasets
- leave-one-dataset-out external validation
- calibration and selective triage analyses

That full workflow should remain reproducible in a research environment, but it should not be the default GitHub onboarding path because it is:

- heavier to set up
- more complex to document
- less friendly for first-time users

## Redistribution guidance

The safest default is:

- do not commit full raw public datasets into the Git repository
- provide setup instructions, manifest examples, and subset-generation scripts instead
- optionally distribute only a very small subset when the source dataset terms clearly allow redistribution

As of the current official dataset pages consulted for release planning:

- the Chest-wall lung sound dataset Mendeley record lists `CC BY 4.0`
- the RespiratoryDatabase@TR Mendeley record lists `CC BY 4.0`
- ICBHI 2017 is publicly accessible through the official challenge site, but redistribution policy should be checked separately before bundling raw files

## Recommended GitHub presentation

The repository homepage should present:

1. a quick sample command
2. a note that the bundled sample audio is synthetic
3. the expected sample manifest format
4. a short note that full paper reproduction requires the complete public datasets

This keeps the repository focused on the model contribution while staying lightweight and easy to run.
