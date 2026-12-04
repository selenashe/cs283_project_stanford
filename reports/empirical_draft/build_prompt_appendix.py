#!/usr/bin/env python3
"""Build the standalone prompt appendix from the verified three-chat user log.

The JSON retains every retrieved user-role message. The appendix excludes three
scheduled automation invocations and displays user clarification answers without
the app-generated question envelope. It never includes assistant reasoning.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
LOG = HERE / 'ai_prompt_log.json'
ATTACHMENT = HERE / 'ai_prompt_attachment.txt'
LOCAL_TZ = ZoneInfo('America/Los_Angeles')


def text_of(prompt):
    return '\n'.join(c.get('text', '') for c in prompt['content'] if c.get('type') in ['text', 'input_text'])


def tex_escape(text):
    mapping = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
               '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(mapping.get(c, c) for c in text)



def main():
    log = json.loads(LOG.read_text())
    total = omitted = 0
    for chat in log['chats']:
        for p in chat['prompts']:
            raw = text_of(p)
            if raw.lstrip().startswith('Scheduled PrivacyLens monitoring check, requested by the user every 15 minutes.'):
                p['included_in_pdf'] = False
                p['exclusion_reason'] = 'Automatically invoked scheduled monitoring instruction, not a new human-authored prompt.'
                omitted += 1
                continue
            p['included_in_pdf'] = True
            p['prompt_kind'] = 'user_message'
            rendered = raw
            if raw.lstrip().startswith('<send_user_message_question_reply>'):
                inner = raw.split('<send_user_message_question_reply>', 1)[1].split('</send_user_message_question_reply>', 1)[0]
                replies = json.loads(inner)
                rendered = '\n\n'.join(r['answer'] for r in replies)
                p['prompt_kind'] = 'user_clarification_answer'
            p['rendered_prompt_text'] = rendered
            total += 1
    if ATTACHMENT.exists():
        attached_text = ATTACHMENT.read_text()
        log['pasted_text_attachment'] = {'source_path': str(ATTACHMENT), 'text': attached_text,
                                         'sha256': hashlib.sha256(ATTACHMENT.read_bytes()).hexdigest(),
                                         'context': 'User-supplied attachment to the first prompt in Add OLMo 7B probing analysis.'}
    else:
        attached_text = log['pasted_text_attachment']['text']
    log['rendered_human_prompt_count'] = total
    log['excluded_scheduled_automation_count'] = omitted
    log['rendering_note'] = ('Ordinary prompts are reproduced verbatim, including original spelling, markup, and attachment references. '
                             'For structured clarification replies only the exact user answer is displayed; raw envelopes remain in this JSON. '
                             'User-supplied pasted-text attachment is reproduced separately. PDF attachment contents are not duplicated.')
    LOG.write_text(json.dumps(log, ensure_ascii=False, indent=2) + '\n')

    lines = [r'\documentclass[10pt,letterpaper]{article}', r'\usepackage{empirical}', r'\usepackage{fvextra}',
             r'\DefineVerbatimEnvironment{PromptText}{Verbatim}{fontsize=\normalsize,breaklines=true,breakanywhere=true,tabsize=4,baselinestretch=1}',
             r'\begin{document}', r'\hypersetup{pageanchor=false}', r'\begin{titlepage}', r'\centering', r'\vspace*{1in}',
             r'{\Large\bfseries AI Assistance: User Prompt Appendix\par}', r'\vspace{0.3in}',
             r'{\large Separating Authorization and Audience Scope in Privacy-Sensitive Language Model Decisions\par}',
             r'\vspace{0.5in}', r'Selena She\par', r'Stanford ID: 009599299\par', r'\vspace{0.2in}',
             r'CS283 --- Empirical Research Project\par', r'December 3, 2026\par', r'\vfill',
             tex_escape(f'{total} human-authored prompts and clarification answers from three project chats; one user-supplied pasted-text attachment.'),
             r'\end{titlepage}', r'\hypersetup{pageanchor=true}', r'\section*{Scope and disclosure}',
             ('AI assistance was used in the project chats for research planning, benchmark adaptation, experimental implementation, '
              'analysis and visualization, interpretation, and preparation of the first report draft. This document records the human '
              'prompts available in the three chats listed below, through the current report request and the additional course instructions. '
              'It does not claim to include any separate AI history used to prepare the earlier milestone documents.'),
             '',
             ('Prompt wording, spelling, and markup are preserved. App-generated environments, assistant responses, tool activity, '
              'and three scheduled monitoring invocations are excluded. Structured clarification replies show the user\'s exact answer '
              'without the app-generated envelope. File references remain as supplied; the text attachment submitted with the probing '
              'request is reproduced at the end. PDF attachment contents are not duplicated. Times are Pacific Standard Time (PST).'),
             '']
    number = 0
    for chat in log['chats']:
        lines += [r'\section*{' + tex_escape(chat['title']) + '}',
                  r'\noindent Chat identifier: \texttt{' + tex_escape(chat['thread_id']) + r'}\par']
        for p in chat['prompts']:
            if not p['included_in_pdf']:
                continue
            number += 1
            stamp = p.get('user_message_timestamp_utc')
            if stamp:
                date = datetime.fromisoformat(stamp.replace('Z', '+00:00')).astimezone(LOCAL_TZ)
            else:
                date = datetime.fromtimestamp(p['turn_started_at'], timezone.utc).astimezone(LOCAL_TZ)
            label = f'Prompt {number} --- {date:%B %d, %Y, %I:%M %p} PST'
            if p['prompt_kind'] == 'user_clarification_answer':
                label += ' (clarification answer)'
            lines += [r'\subsection*{' + tex_escape(label) + '}', r'\begin{PromptText}',
                      p['rendered_prompt_text'].strip('\n'), r'\end{PromptText}', '']
    assert number == total
    lines += [r'\section*{User-supplied pasted-text attachment}',
              ('The following plan was supplied as a text attachment with Prompt 28, the first prompt in '
               r'\emph{Add OLMo 7B probing analysis}. It is included as material submitted to the AI, not as a statement '
               'that every proposed step was subsequently completed.'),
              r'\begin{PromptText}', attached_text.strip('\n'), r'\end{PromptText}', r'\end{document}', '']
    rendered = '\n'.join(lines)
    assert rendered.count('\\begin{PromptText}') == total + 1
    (HERE / 'ai_prompt_appendix.tex').write_text(rendered)
    print(f'Wrote ai_prompt_appendix.tex: {total} human prompts, {omitted} excluded scheduled invocations, 1 pasted-text attachment.')
    print('Prompt counts:', {c['title']: sum(p['included_in_pdf'] for p in c['prompts']) for c in log['chats']})


if __name__ == '__main__':
    main()
