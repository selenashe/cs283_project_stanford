#!/usr/bin/env python3
"""Build the paper and separate prompt appendix, refreshing the paper's word count."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from xml.sax.saxutils import escape

from build_prompt_appendix import build_prompt_appendix, verify_rendered_prompts

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/paper'
BUILD = ROOT / 'build/paper'
OUTPUT = ROOT / 'reports/CS283_final_report.pdf'
PROMPT_OUTPUT = ROOT / 'reports/CS283_AI_prompt_appendix.pdf'


def compile_document(stem, env):
    """Compile a standalone LaTeX source and reject unresolved layout/font warnings."""
    compile_log = BUILD / ('compile.log' if stem == 'main' else f'compile_{stem}.log')
    with compile_log.open('w') as log:
        result = subprocess.run(['latexmk', '-xelatex', '-interaction=nonstopmode', '-halt-on-error',
                                 '-outdir=' + str(BUILD), stem + '.tex'], cwd=SOURCE, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'PDF compilation failed; see {compile_log}. Arial is required; no font substitution is used.')
    source_log = BUILD / f'{stem}.log'
    if re.search(r'undefined|Overfull|Missing character|Rerun to get', source_log.read_text(), re.I):
        raise RuntimeError(f'Unresolved reference, font, or layout warning: {source_log}')
    pdf = BUILD / f'{stem}.pdf'
    text = subprocess.check_output(['pdftotext', '-layout', str(pdf), '-'], text=True)
    info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
    pages = int(re.search(r'Pages:\s+(\d+)', info).group(1))
    return pdf, text, pages


def build_report():
    """Build and verify both submission PDFs in an ignored compilation directory."""
    prompt_appendix = build_prompt_appendix()
    for command in ('texcount', 'latexmk', 'xelatex', 'biber', 'pdfinfo', 'pdftotext'):
        if shutil.which(command) is None:
            raise RuntimeError(f'Missing {command}; install the TeX/PDF tools listed in README.md')
    BUILD.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    font_dir = env.get('CS283_ARIAL_FONT_DIR')
    if font_dir:
        fonts = Path(font_dir).expanduser().resolve()
        if not fonts.is_dir():
            raise ValueError(f'Arial font directory does not exist: {fonts}')
        config = BUILD / 'fonts.conf'
        config.write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n'
                          '<fontconfig><include>/etc/fonts/fonts.conf</include><dir>' + escape(str(fonts)) +
                          '</dir><cachedir>' + escape(str(BUILD / 'font-cache')) + '</cachedir></fontconfig>\n')
        env['FONTCONFIG_FILE'] = str(config)
    count = int(subprocess.check_output(['texcount', '-brief', str(SOURCE / 'paper.tex')], text=True).split('+')[0])
    (SOURCE / 'wordcount.tex').write_text('% Main prose only; see the repository README.\n'
                                         '\\newcommand{\\MainWordCount}{' + str(count) + '}\n')
    pdf, text, pages = compile_document('main', env)
    if f'Main prose word count: {count}' not in text.split('\f')[0]:
        raise RuntimeError('Rendered cover does not match the recalculated word count')
    if 'User Prompts from the Five Project Chats' in text or 'Appendix C.' in text:
        raise RuntimeError('The prompt appendix must be separate from the main paper')
    prompt_pdf, prompt_text, prompt_pages = compile_document('ai_prompt_appendix', env)
    prompt_appendix.update(all_prompt_text_verified_in_pdf=verify_rendered_prompts(prompt_text),
                           standalone_document=True, pdf_pages=prompt_pages,
                           pdf=str(PROMPT_OUTPUT.relative_to(ROOT)))
    aux = (BUILD / 'main.aux').read_text()
    main_pages = int(re.search(r'\\newlabel\{main:lastpage\}\{\{[^}]+\}\{(\d+)\}', aux).group(1))
    shutil.copy2(pdf, OUTPUT)
    shutil.copy2(prompt_pdf, PROMPT_OUTPUT)
    record = dict(main_prose_words=count, main_pages=main_pages, pdf_pages=pages,
                  user_prompt_appendix=prompt_appendix,
                  count_convention='Abstract and Sections 1–7 prose; excludes headings, captions, tables, references, and appendices.',
                  pdf=str(OUTPUT.relative_to(ROOT)))
    (ROOT / 'reports/build_summary.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))
    return record


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        build_report()
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == '__main__':
    main()
