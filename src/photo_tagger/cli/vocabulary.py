"""The ``vocabulary`` command: build a keyword list from the keywords photos carry."""

from pathlib import Path  # noqa: TC003 - cyclopts resolves the flag annotations at runtime.
from typing import TYPE_CHECKING, Annotated, Any

from cyclopts import Parameter, validators
from loguru import logger
from rich.console import Console
from rich.markup import escape as escape_markup

from photo_tagger import telemetry
from photo_tagger.cli.options import (
    DEFAULT_EXTENSIONS,
    DEFAULT_PROVIDER_OPTIONS,
    DEFAULT_RECURSIVE,
    ProviderConfig,
    VocabularyBuildConfig,
    expand_home,
    to_trim_rules,
)
from photo_tagger.config_file import export_exiftool_path
from photo_tagger.discovery import resolve_image_batch
from photo_tagger.errors import (
    DiscoveryError,
    PhotoTaggerError,
)
from photo_tagger.vocabulary import VocabularyError
from photo_tagger.vocabulary.build import (
    BuildCallbacks,
    VocabularyBuildOutcome,
    VocabularyBuildRequest,
    build_vocabulary,
)


if TYPE_CHECKING:
    from photo_tagger.vocabulary.organize import OrganizeStats
    from photo_tagger.vocabulary.trim import KeywordCensus, TrimResult


def organize(
    result: TrimResult,
    **options: Any,  # noqa: ANN401 - forwarded as is to the real organize.
) -> tuple[TrimResult, OrganizeStats]:
    """
    Run the model pass of ``--organize``.

    The real one is imported here, not at the top: it loads the model SDKs, which cost more than
    half a second, and a build without ``--organize`` never needs them.
    """
    from photo_tagger.vocabulary.organize import organize as run  # noqa: PLC0415

    return run(result, **options)


def _census_source(inputs: list[Path] | None, from_export: Path | None) -> str:
    """Name where a vocabulary census came from, for telemetry: photos, an export, or both."""
    if inputs and from_export:
        return "both"
    return "export" if from_export else "photos"


def vocabulary(  # noqa: PLR0913 - every parameter is a separate concern of the command.
    inputs: Annotated[
        list[Path] | None,
        Parameter(
            converter=expand_home,
            name=("--input", "-i"),
            validator=validators.Path(exists=True),
            help="Photos or folders to read existing keywords from (repeat this option)",
        ),
    ] = None,
    *,
    output: Annotated[
        Path,
        Parameter(
            converter=expand_home,
            name=("--output", "-o"),
            validator=validators.Path(file_okay=True, dir_okay=False),
            help="Where to write the vocabulary file",
        ),
    ],
    from_export: Annotated[
        Path | None,
        Parameter(
            converter=expand_home,
            name=("--from-export",),
            validator=validators.Path(exists=True, file_okay=True, dir_okay=False),
            help=(
                "Read a Lightroom keyword export (.txt or .csv) instead of, or as well as, the "
                "photos. Counts from an export are tree occurrences, not photos"
            ),
        ),
    ] = None,
    image_extensions: Annotated[
        str,
        Parameter(name=("--ext", "--extensions"), help="Extensions to scan for (case insensitive)"),
    ] = DEFAULT_EXTENSIONS,
    recursive: Annotated[
        bool,
        Parameter(name=("--recursive", "-r"), help="Scan subdirectories too"),
    ] = DEFAULT_RECURSIVE,
    build: Annotated[VocabularyBuildConfig, Parameter(name="*")] = VocabularyBuildConfig(),  # noqa: B008
    provider: Annotated[ProviderConfig, Parameter(name="*")] = DEFAULT_PROVIDER_OPTIONS,
) -> None:
    """
    Build a controlled vocabulary from the keywords a library already uses.

    ``--vocabulary-strict`` is what stops a catalog sprawling, and it needs a keyword file worth
    enforcing. This writes one: point it at your photos and it reads the keywords they already carry
    (through exiftool, so any application that writes XMP or IPTC works, not only Lightroom), counts
    how often each is used, and keeps the ones that earn their place.

    ``--from-export`` reads a Lightroom keyword export instead, for a catalog that is not on this
    machine. Its counts are occurrences in the keyword tree rather than photos, which is a weaker
    signal; prefer the photos when you have them.

    ``--organize`` adds a model pass over the keywords that survived, for the two things counting
    cannot settle: which of them are synonyms of each other, and what hierarchy they should have. It
    never decides what to keep and never invents a keyword.

    Nothing is written to your photos or your catalog. The output is a file to review and edit, plus
    an optional ``--report`` naming every keyword that was dropped and why.
    """
    export_exiftool_path()
    console = Console()
    if not inputs and from_export is None:
        logger.error("vocabulary_no_source")
        console.print("[red]Pass --input/-i and/or --from-export to build a vocabulary.[/red]")
        raise SystemExit(1)

    rules = to_trim_rules(build)
    try:
        photo_paths = (
            tuple(resolve_image_batch(inputs, image_extensions, recursive=recursive))
            if inputs
            else ()
        )
    except DiscoveryError as exc:
        logger.error("vocabulary_source_unreadable", error=str(exc))
        console.print(f"[red]Could not read the keyword source: {escape_markup(str(exc))}[/red]")
        raise SystemExit(1) from exc

    def _on_trimmed(census: KeywordCensus, trimmed: TrimResult) -> None:
        telemetry.note(
            source=_census_source(inputs, from_export),
            keywords_read=len(census.uses),
            keywords_kept=len(trimmed.kept),
            keywords_dropped=len(trimmed.dropped),
        )

    def _on_organize(kept: int, model_name: str) -> None:
        console.print(f"Organizing {kept} keyword(s) with {escape_markup(model_name)}...")

    request = VocabularyBuildRequest(
        output=output,
        photo_paths=photo_paths,
        export_file=from_export,
        rules=rules,
        flat=build.flat,
        report_file=build.report_file,
        organize_workers=build.organize_workers,
        provider_name=provider.provider_name if build.organize else None,
        model_name=provider.model_name,
        api_base_url=provider.api_base_url,
        api_key=provider.api_key,
        retries=provider.retries,
        output_language=build.output_language,
    )
    try:
        outcome = build_vocabulary(
            request,
            callbacks=BuildCallbacks(on_trimmed=_on_trimmed, on_organize=_on_organize),
            organize_fn=organize,
        )
    except (DiscoveryError, VocabularyError, UnicodeDecodeError) as exc:
        # UnicodeDecodeError is a ValueError, not an OSError: a keyword export saved as UTF-16 (or
        # a binary file chosen by mistake) is a bad input, not a crash. A missing ExifTool arrives
        # here as a DiscoveryError, so the OSError below only ever means the write failed.
        logger.error("vocabulary_source_unreadable", error=str(exc))
        console.print(f"[red]Could not read the keyword source: {escape_markup(str(exc))}[/red]")
        raise SystemExit(1) from exc
    except PhotoTaggerError as exc:
        # The trimmed list is already worth writing, but silently downgrading to it would hide
        # that the organize pass the user asked for never ran.
        logger.error("vocabulary_organize_failed", error=str(exc))
        console.print(f"[red]{escape_markup(str(exc))}[/red]")
        raise SystemExit(1) from exc
    except OSError as exc:
        logger.error("vocabulary_write_failed", error=str(exc))
        console.print(f"[red]Could not write vocabulary: {escape_markup(str(exc))}[/red]")
        raise SystemExit(1) from exc

    _print_outcome(console, outcome, output, build.report_file)


def _print_outcome(
    console: Console,
    outcome: VocabularyBuildOutcome,
    output: Path,
    report_file: Path | None,
) -> None:
    """Say what the build wrote, or end the command with exit 1 when it wrote nothing."""
    if outcome.empty or outcome.result is None:
        console.print("[yellow]No keywords found: nothing to build a vocabulary from.[/yellow]")
        raise SystemExit(1)

    result = outcome.result
    if not result.kept:
        console.print(
            "[yellow]No keyword is used often enough to keep (see --min-uses), so no file was "
            "written.[/yellow]",
        )
        raise SystemExit(1)
    safe_out = escape_markup(str(output))
    console.print(
        f"Read {len(outcome.census.uses)} keyword(s) from {escape_markup(outcome.source)}.",
    )
    console.print(f"[green]Wrote {len(result.kept)} keyword(s) to {safe_out}[/green]")
    if report_file is not None:
        console.print(f"Dropped {len(result.dropped)}; see {escape_markup(str(report_file))}")
    console.print(
        "\nReview the file, then tag with it:\n"
        f"  photo-tagger -i PHOTOS --vocabulary {safe_out} --vocabulary-strict",
    )
