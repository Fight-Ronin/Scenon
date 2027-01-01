"""Scenon's 8.x autonomous video-to-world pipeline.

The pipeline uses scenon.creation for deterministic observation, construction
and verification, scenon.world for style-specific authoring and scenon.delivery
for Godot packaging.
"""
from pathlib import Path

from ..core.styles import STYLES as DELIVERY_STYLES

STYLES = ("auto", *DELIVERY_STYLES)


def configure(parser):
    parser.add_argument("source", type=Path, help="Video file, photo folder, or calibrated capture directory")
    parser.add_argument("destination", type=Path, help="New directory for Game.zip, Source and Review.html")
    parser.add_argument("--intent", required=True, help="Natural-language description of style, locks, edits and route")
    parser.add_argument("--style", default="auto", choices=STYLES,
                        help=f"Creation route: auto (inferred from intent), {', '.join(STYLES[1:-1])} or {STYLES[-1]}")
    parser.add_argument("--style-spec", metavar="PATH_OR_THEME", default=None,
                        help="Local style.json, theme directory, or built-in theme name")
    parser.add_argument("--reuse-binding", type=Path, default=None,
                        help="Reuse objects, permissions and walk endpoints from a stage2_binding.json file")
    parser.add_argument("--hero-library", type=Path, help="Local Genshin or Endfield asset directory or index.json")
    parser.add_argument("--hero-provider", choices=("none", "tripo", "meshy", "http", "command"), default="none",
                        help="Opt into generation for --hero-cloud-uids or --cloud-focal only (default: none)")
    parser.add_argument("--hero-provider-url", metavar="URL", help="Generation endpoint for the HTTP provider")
    parser.add_argument("--hero-provider-cmd", metavar="CMD", help="Local generator command, parsed without a shell")
    parser.add_argument("--hero-model-version", help="Override the selected hero provider's model version")
    parser.add_argument("--concept-provider", choices=("none", "gemini", "openai", "http", "command"), default="none",
                        help="Style each crop with a brief before sending it to --hero-provider")
    parser.add_argument("--concept-endpoint", metavar="URL", help="HTTP concept service URL")
    parser.add_argument("--concept-command", metavar="CMD", help="Local concept image editor command")
    parser.add_argument("--concept-model-version", help="Override the selected concept provider's model version")
    parser.add_argument("--cloud-uids", "--hero-cloud-uids", metavar="UID", nargs="+", default=(),
                        help="Allow the selected provider to receive crops of these objects")
    parser.add_argument("--cloud-focal", metavar="N", type=int, default=0,
                        help="Also allow crops of the N largest observable props without a local fit")
    parser.add_argument("--hero-cache", metavar="DIR", type=Path, help="Private cache (default: WORK_DIR/hero_cache)")
    parser.add_argument("--model", help="Optional Codex model override for visual authoring")
    parser.add_argument("--godot", help="Godot 4 executable, defaults to GODOT or godot on PATH")
    parser.add_argument("--alive", action="store_true", help="Enable style-driven ambient life and interactive props")
    parser.add_argument("--render", action="store_true", help="Also render review cameras using Forward+")
    parser.add_argument("--max-frames", type=int, default=36, help="Maximum keyframes to extract when ingesting video")
    parser.add_argument("--max-edge", type=int, default=768, help="Maximum image edge in pixels when ingesting video")
    parser.add_argument("--work-dir", type=Path, help="Private scratch/checkpoint directory kept outside destination")
    parser.add_argument("--resume", action="store_true", help="Reuse completed ingest/observation/binding/refinement checkpoints")
    parser.add_argument("--refine-rounds", type=int, default=2,
                        help="Maximum autonomous critique/repair rounds after draft (0 disables refinement)")
    parser.add_argument("--polish", action="store_true",
                        help="Allow a soft geometry/visual polish round even when all hard gates pass")
    parser.add_argument("--skip-deliver", action="store_true", help="Stop after scene compilation without Godot bake")
    parser.add_argument("--allow-failed-preview", action="store_true",
                        help="Keep a diagnostic preview inside work_dir after strict engineering acceptance fails")
    parser.set_defaults(run=run, parser=parser)


def _hero_provider(name, endpoint, command, model_version, cloud_uids, cloud_focal, *,
                   concept_name=None, concept_endpoint=None, concept_command=None, concept_model_version=None):
    if type(cloud_focal) is not int or cloud_focal < 0:
        raise ValueError("--cloud-focal must be a non-negative integer")
    if endpoint is not None and name != "http":
        raise ValueError("--hero-provider-url requires --hero-provider http")
    if command is not None and name != "command":
        raise ValueError("--hero-provider-cmd requires --hero-provider command")
    if model_version is not None and (name in (None, "none") or not model_version.strip()):
        raise ValueError("--hero-model-version requires a provider and a nonempty version")
    if endpoint is not None and not endpoint.strip():
        raise ValueError("--hero-provider-url must be a nonempty HTTP(S) URL")
    has_concept = concept_name not in (None, "", "none")
    if concept_endpoint is not None and concept_name != "http":
        raise ValueError("--concept-endpoint requires --concept-provider http")
    if concept_endpoint is not None and not str(concept_endpoint).strip():
        raise ValueError("--concept-endpoint must be a nonempty HTTP(S) URL")
    if concept_command is not None and concept_name != "command":
        raise ValueError("--concept-command requires --concept-provider command")
    if concept_model_version is not None and (not has_concept or not concept_model_version.strip()):
        raise ValueError("--concept-model-version requires a concept provider and a nonempty version")
    if has_concept and name in (None, "", "none"):
        raise ValueError("--concept-provider requires --hero-provider")
    authorized = bool(cloud_uids or cloud_focal)
    # Validate explicit settings even without selected crops. Do not require
    # environment credentials for an inactive provider.
    if name in (None, "none") or (not authorized and endpoint is None and command is None):
        return None
    from ..adapters.hero_providers import build_hero_provider

    concept = None
    if has_concept:
        from ..adapters.concept_providers import build_concept_provider
        concept = build_concept_provider(concept_name, endpoint=concept_endpoint, command=concept_command,
                                         model_version=concept_model_version)
    try:
        provider = build_hero_provider(name, endpoint=endpoint, command=command,
                                       model_version=model_version, concept_provider=concept)
    except ValueError:
        if name == "command":
            raise ValueError("Expected a nonempty, properly quoted --hero-provider-cmd or SCENON_HERO_COMMAND") from None
        raise
    return provider if authorized else None


def create(source, destination, intent: str, *, hero_provider: str | None = None,
           hero_model_version: str | None = None, hero_provider_url: str | None = None,
           hero_provider_cmd=None, concept_provider: str | None = None, concept_endpoint: str | None = None,
           concept_command=None, concept_model_version: str | None = None,
           cloud_uids=(), cloud_focal: int = 0, **options) -> dict:
    """Create a world, configuring a named generator only for explicitly authorized crops."""
    from .pipeline import create_world

    provider = _hero_provider(hero_provider, hero_provider_url, hero_provider_cmd, hero_model_version,
                              cloud_uids, cloud_focal, concept_name=concept_provider,
                              concept_endpoint=concept_endpoint, concept_command=concept_command,
                              concept_model_version=concept_model_version)
    return create_world(source, destination, intent, hero_provider=provider, cloud_uids=cloud_uids,
                        cloud_focal=cloud_focal, **options)


def run(args):
    from ..core.executables import godot_executable

    if any(not uid.strip() for uid in args.cloud_uids):
        args.parser.error("--cloud-uids requires nonempty object IDs")
    try:
        provider = _hero_provider(args.hero_provider, args.hero_provider_url, args.hero_provider_cmd,
                                  args.hero_model_version, args.cloud_uids, args.cloud_focal,
                                  concept_name=args.concept_provider, concept_endpoint=args.concept_endpoint,
                                  concept_command=args.concept_command,
                                  concept_model_version=args.concept_model_version)
    except ValueError as exc:
        args.parser.error(str(exc))

    from .pipeline import create_world

    godot = None if args.skip_deliver else godot_executable(args.godot)
    report = create_world(
        args.source,
        args.destination,
        args.intent,
        style=args.style,
        style_spec=args.style_spec,
        reuse_binding=args.reuse_binding,
        hero_library=args.hero_library,
        hero_provider=provider,
        cloud_uids=args.cloud_uids,
        cloud_focal=args.cloud_focal,
        hero_cache=args.hero_cache,
        godot=godot,
        model=args.model,
        render=args.render, alive=args.alive,
        max_frames=args.max_frames,
        max_edge=args.max_edge,
        work_dir=args.work_dir,
        resume=args.resume,
        skip_deliver=args.skip_deliver,
        allow_failed_preview=args.allow_failed_preview,
        refine_rounds=args.refine_rounds,
        polish=args.polish,
    )
    if report["status"] == "preview_failed":
        print("Diagnostic preview only.", report["acceptance"]["reason"])
    print(report.get("review_html") or report["scene_dir"])
