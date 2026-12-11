#!/usr/bin/env python3
"""
Launcher for interactive click-based lesion/change tool.

Usage examples:
  python src_simulated/test_scripts_DA/launch_interactive_click_tool.py
  python src_simulated/test_scripts_DA/launch_interactive_click_tool.py --subject 59081
  python src_simulated/test_scripts_DA/launch_interactive_click_tool.py --subject 59081 --all-files
  python src_simulated/test_scripts_DA/launch_interactive_click_tool.py --subject 59081 --file-index 2
"""

import argparse
import os
import subprocess
import sys
from typing import List, Tuple


DEFAULT_SUBJECTS = ["59081", "26184", "59228"]
DEFAULT_BASE_DIR = "niv_raw_data/Nipah_IRF_data/Low_field_data_DA"
DEFAULT_OUTPUT_DIR = "niv_results/evaluate_lesion_test/interactive_clicks"


def _list_subjects(base_dir: str) -> List[str]:
    if not os.path.isdir(base_dir):
        return []
    dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    return sorted(dirs)


def _list_nifti_files(subject_dir: str) -> List[str]:
    if not os.path.isdir(subject_dir):
        return []
    files = [
        f for f in os.listdir(subject_dir)
        if f.endswith(".nii") or f.endswith(".nii.gz")
    ]
    files.sort()
    return files


def _prompt_choice(prompt: str, valid_count: int) -> int:
    while True:
        raw = input(prompt).strip()
        if not raw.isdigit():
            print("Please enter a valid number.")
            continue
        idx = int(raw)
        if 1 <= idx <= valid_count:
            return idx - 1
        print(f"Please choose between 1 and {valid_count}.")


def _prompt_multi_indices(prompt: str, valid_count: int) -> List[int]:
    while True:
        raw = input(prompt).strip().lower()
        if raw in {"a", "all"}:
            return list(range(valid_count))

        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            print("Please enter one or more indices like 1,2,5 or 'all'.")
            continue

        ok = True
        out = []
        for p in parts:
            if not p.isdigit():
                ok = False
                break
            idx = int(p)
            if idx < 1 or idx > valid_count:
                ok = False
                break
            out.append(idx - 1)

        if not ok:
            print(f"Invalid selection. Use numbers between 1 and {valid_count}, or 'all'.")
            continue

        return sorted(list(set(out)))


def _resolve_subjects(args, available_subjects: List[str]) -> List[str]:
    if args.subject:
        if args.subject not in available_subjects:
            raise ValueError(f"Subject '{args.subject}' not found in {args.base_dir}")
        return [args.subject]

    if args.subjects:
        requested = [s.strip() for s in args.subjects.replace(" ", "").split(",") if s.strip()]
        missing = [s for s in requested if s not in available_subjects]
        if missing:
            raise ValueError(f"Subjects not found: {missing}")
        return requested

    if args.interactive:
        print("\nAvailable subjects:")
        for i, s in enumerate(available_subjects, start=1):
            print(f"  {i}. {s}")
        idx = _prompt_choice("Choose one subject (number): ", len(available_subjects))
        return [available_subjects[idx]]

    # Non-interactive fallback
    default_present = [s for s in DEFAULT_SUBJECTS if s in available_subjects]
    if default_present:
        return default_present
    return available_subjects[:1]


def _resolve_files(args, subject: str, files: List[str]) -> List[str]:
    if args.file_index is not None:
        if args.file_index < 1 or args.file_index > len(files):
            raise ValueError(f"--file-index must be between 1 and {len(files)}")
        return [files[args.file_index - 1]]

    if args.all_files:
        return files

    if args.interactive:
        print(f"\nSubject {subject} files:")
        for i, f in enumerate(files, start=1):
            print(f"  {i}. {f}")
        selected = _prompt_multi_indices(
            "Choose file index/indices (e.g. 1,3) or 'all': ",
            len(files)
        )
        return [files[i] for i in selected]

    # Non-interactive default: first file only
    return [files[0]]


def _run_click_tool(
    python_exe: str,
    click_tool_path: str,
    input_nii: str,
    output_dir: str,
    slice_index: int,
    max_clicks: int,
    save_click_figure: bool,
    run_synthesis: bool,
    model_path: str,
    context_params_base: str,
    field_strength: float,
    scale_context: bool,
    point_slice_offsets: str,
    case_tag: str,
):
    cmd = [
        python_exe,
        click_tool_path,
        "--input-nii", input_nii,
        "--output-dir", output_dir,
        "--slice-index", str(slice_index),
        "--max-clicks", str(max_clicks),
        "--save-click-figure", "true" if save_click_figure else "false",
        "--run-synthesis", "true" if run_synthesis else "false",
        "--model-path", model_path,
        "--context-params-base", context_params_base,
        "--field-strength", str(field_strength),
        "--scale-context", "true" if scale_context else "false",
        f"--point-slice-offsets={point_slice_offsets}",
    ]

    if case_tag.strip():
        cmd += ["--case-tag", case_tag.strip()]

    print("\n[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Launch interactive click lesion tool by subject/file")
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR, help="Base directory containing subject folders")
    parser.add_argument("--subject", default=None, help="Single subject id (e.g. 59081)")
    parser.add_argument("--subjects", default=None, help="Comma-separated subject ids")
    parser.add_argument("--file-index", type=int, default=None, help="1-based file index to run")
    parser.add_argument("--all-files", action="store_true", help="Run all files for selected subject(s)")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output root directory")
    parser.add_argument("--slice-index", type=int, default=-1, help="Slice index for clicking (-1 means middle)")
    parser.add_argument("--max-clicks", type=int, default=4, help="Maximum click points (1-4)")
    parser.add_argument("--save-click-figure", action="store_true", help="Save selected click points figure")
    parser.add_argument("--run-synthesis", action="store_true", help="Run synthesis and save synth outputs")
    parser.add_argument("--no-run-synthesis", action="store_true", help="Disable synthesis and save only changed inputs")
    parser.add_argument(
        "--model-path",
        default="niv_results/outputs_src_cyclegan_context/cyclegan_lfmri20t1w_lfsimulated_context_500_v1/g_AtoB_000500.keras",
        help="Path to generator model"
    )
    parser.add_argument(
        "--context-params-base",
        default="niv_raw_data/Nipah_IRF_data/LFMRI_DATA_IRF_ALL_PARAMS_1",
        help="Base directory containing JSON scan-parameter files"
    )
    parser.add_argument("--field-strength", type=float, default=0.05, help="Field strength for context vector")
    parser.add_argument("--scale-context", action="store_true", help="Enable context scaling")
    parser.add_argument("--no-scale-context", action="store_true", help="Disable context scaling")
    parser.add_argument(
        "--point-slice-offsets",
        default="0",
        help="Comma-separated z offsets to apply each click across slices (e.g. -2,-1,0,1,2)"
    )
    parser.add_argument("--num-cases", type=int, default=1, help="Number of point-selection cases per file")
    parser.add_argument("--case-prefix", default="point_case", help="Prefix for case tags")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for subject/file choices in terminal"
    )

    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    click_tool_path = os.path.join(script_dir, "interactive_click_lesion_interface.py")
    if not os.path.exists(click_tool_path):
        raise FileNotFoundError(f"Interactive tool not found: {click_tool_path}")

    max_clicks = max(1, min(int(args.max_clicks), 4))

    available_subjects = _list_subjects(args.base_dir)
    if not available_subjects:
        raise FileNotFoundError(f"No subject folders found in: {args.base_dir}")

    subjects = _resolve_subjects(args, available_subjects)

    print(f"[INFO] Base dir: {args.base_dir}")
    print(f"[INFO] Selected subjects: {subjects}")
    print(f"[INFO] Output dir: {args.output_dir}")

    if args.scale_context and args.no_scale_context:
        raise ValueError("Use either --scale-context or --no-scale-context, not both.")

    if args.run_synthesis and args.no_run_synthesis:
        raise ValueError("Use either --run-synthesis or --no-run-synthesis, not both.")

    scale_context = True
    if args.no_scale_context:
        scale_context = False
    elif args.scale_context:
        scale_context = True

    run_synthesis = True
    if args.no_run_synthesis:
        run_synthesis = False
    elif args.run_synthesis:
        run_synthesis = True

    for subject in subjects:
        subject_dir = os.path.join(args.base_dir, subject)
        files = _list_nifti_files(subject_dir)
        if not files:
            print(f"[SKIP] No NIfTI files in {subject_dir}")
            continue

        selected_files = _resolve_files(args, subject, files)
        print(f"\n[INFO] Subject {subject}: {len(selected_files)} file(s) selected")

        for fname in selected_files:
            input_nii = os.path.join(subject_dir, fname)
            for case_idx in range(max(1, args.num_cases)):
                case_tag = ""
                if args.num_cases > 1:
                    case_tag = f"{args.case_prefix}_{case_idx + 1:02d}"

                print(
                    f"\n[CASE] Subject={subject} file={fname} "
                    f"case={case_tag if case_tag else 'single'}"
                )
                _run_click_tool(
                    python_exe=sys.executable,
                    click_tool_path=click_tool_path,
                    input_nii=input_nii,
                    output_dir=args.output_dir,
                    slice_index=args.slice_index,
                    max_clicks=max_clicks,
                    save_click_figure=args.save_click_figure,
                    run_synthesis=run_synthesis,
                    model_path=args.model_path,
                    context_params_base=args.context_params_base,
                    field_strength=args.field_strength,
                    scale_context=scale_context,
                    point_slice_offsets=args.point_slice_offsets,
                    case_tag=case_tag,
                )

    print("\n[DONE] Launcher finished.")


if __name__ == "__main__":
    main()
