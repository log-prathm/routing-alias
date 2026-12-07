"""Typeset the generated manuscript and the data-selection appendix."""
import ctypes
from ctypes.util import find_library
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from markdown_it import MarkdownIt


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Rectangle(ctypes.Structure):
    _fields_ = [(n,ctypes.c_double) for n in ['x','y','width','height']]


def svg_pdf(source,destination):
    """Render the original SVG, preserving its coordinates/data and fonts."""
    rsvg = ctypes.CDLL(find_library('rsvg-2')); cairo = ctypes.CDLL(find_library('cairo'))
    obj = ctypes.CDLL(find_library('gobject-2.0'))
    rsvg.rsvg_handle_new_from_file.argtypes = [ctypes.c_char_p,ctypes.c_void_p]
    rsvg.rsvg_handle_new_from_file.restype = ctypes.c_void_p
    rsvg.rsvg_handle_get_intrinsic_size_in_pixels.argtypes = [ctypes.c_void_p,ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double)]
    rsvg.rsvg_handle_get_intrinsic_size_in_pixels.restype = ctypes.c_int
    rsvg.rsvg_handle_render_document.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.POINTER(Rectangle),ctypes.c_void_p]
    rsvg.rsvg_handle_render_document.restype = ctypes.c_int
    cairo.cairo_pdf_surface_create.argtypes = [ctypes.c_char_p,ctypes.c_double,ctypes.c_double]
    cairo.cairo_pdf_surface_create.restype = ctypes.c_void_p
    cairo.cairo_create.argtypes = [ctypes.c_void_p];cairo.cairo_create.restype = ctypes.c_void_p
    cairo.cairo_scale.argtypes = [ctypes.c_void_p,ctypes.c_double,ctypes.c_double]
    for method in ['cairo_surface_finish','cairo_surface_destroy','cairo_destroy']:
        getattr(cairo,method).argtypes = [ctypes.c_void_p]
    cairo.cairo_surface_status.argtypes = [ctypes.c_void_p];cairo.cairo_surface_status.restype = ctypes.c_int
    obj.g_object_unref.argtypes = [ctypes.c_void_p]
    handle = rsvg.rsvg_handle_new_from_file(os.fsencode(source),None)
    if not handle:raise RuntimeError(f'Cannot load SVG: {source}')
    width,height = ctypes.c_double(),ctypes.c_double()
    if not rsvg.rsvg_handle_get_intrinsic_size_in_pixels(handle,ctypes.byref(width),ctypes.byref(height)):
        raise RuntimeError(f'Missing SVG physical dimensions: {source}')
    surface = cairo.cairo_pdf_surface_create(os.fsencode(destination),width.value*.75,height.value*.75)
    context = cairo.cairo_create(surface);cairo.cairo_scale(context,.75,.75)
    view = Rectangle(0,0,width.value,height.value)
    if not rsvg.rsvg_handle_render_document(handle,context,ctypes.byref(view),None):
        raise RuntimeError(f'SVG render failed: {source}')
    cairo.cairo_surface_finish(surface)
    status = cairo.cairo_surface_status(surface)
    cairo.cairo_destroy(context);cairo.cairo_surface_destroy(surface);obj.g_object_unref(handle)
    if status:raise RuntimeError(f'Cairo PDF status {status}: {source}')
    return width.value*.75,height.value*.75


def escaped(text):
    chars = {'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#',
             '_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','|':r'\textbar{}'}
    result=''.join(chars.get(c,c) for c in text)
    # Break opportunities preserve literal punctuation in long table headers.
    return result.replace('(',r'(\allowbreak ').replace('∥',r'∥\allowbreak ')


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=22mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,textcomp,amsmath,amssymb}
\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}
\DeclareUnicodeCharacter{03B2}{\ensuremath{\beta}}
\DeclareUnicodeCharacter{03BC}{\ensuremath{\mu}}
\DeclareUnicodeCharacter{03C3}{\ensuremath{\sigma}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}
\DeclareUnicodeCharacter{2194}{\ensuremath{\leftrightarrow}}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{2225}{\ensuremath{\Vert}}
\DeclareUnicodeCharacter{2229}{\ensuremath{\cap}}
\DeclareUnicodeCharacter{222A}{\ensuremath{\cup}}
\DeclareUnicodeCharacter{2264}{\ensuremath{\leq}}
\DeclareUnicodeCharacter{2265}{\ensuremath{\geq}}
\usepackage{graphicx,booktabs,longtable,array,caption,pdflscape,enumitem,needspace}
\usepackage{xcolor,seqsplit}
\usepackage[unicode,colorlinks=true,linkcolor=blue,urlcolor=blue,breaklinks=true]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{3em}
\setlist{nosep,leftmargin=1.5em}
\captionsetup{font=small,labelformat=empty}
\sloppy
\begin{document}
"""


class Renderer:
    def __init__(self,source,output):
        self.source = source;self.output = output;self.inline_math = [];self.images = [];self.display_count = 0;self.table_count = 0
        self.parser = MarkdownIt('commonmark',{'html':True}).enable('table')

    def text(self,content):
        parts = re.split(r'(MATHPLACEHOLDER\d+END)',content)
        result = []
        for part in parts:
            match = re.fullmatch(r'MATHPLACEHOLDER(\d+)END',part)
            result.append(r'\('+self.inline_math[int(match[1])]+r'\)' if match else escaped(part))
        return ''.join(result)

    def inline(self,children):
        out = []
        for t in children or []:
            if t.type == 'text':out.append(self.text(t.content))
            elif t.type == 'code_inline':
                if re.fullmatch(r'[0-9a-f]{32,}',t.content):out.append(r'{\ttfamily\seqsplit{'+t.content+'}}')
                else:out.append(r'\texttt{'+self.text(t.content).replace(r'\_',r'\_\allowbreak ')+r'}')
            elif t.type in ['softbreak','hardbreak']:out.append(' ')
            elif t.type == 'strong_open':out.append(r'\textbf{')
            elif t.type == 'em_open':out.append(r'\emph{')
            elif t.type in ['strong_close','em_close','link_close']:out.append('}')
            elif t.type == 'link_open':
                href = t.attrGet('href')
                if href == 'DATA_SELECTION.md':
                    href = r'\#data-selection'
                elif not href.startswith(('http:','https:')):href='run:../'+href
                out.append(r'\hyperlink{data-selection}{' if href == r'\#data-selection' else r'\href{\detokenize{'+href+'}}{')
            elif t.type == 'html_inline':
                if not t.content.startswith('<!--'):raise ValueError(f'Unhandled HTML: {t.content}')
            else:raise ValueError(f'Unhandled inline token: {t.type}')
        return ''.join(out)

    def table(self,tokens,caption=None):
        rows = [];header_count = 0;current = [];in_header = False
        for t in tokens:
            if t.type == 'thead_open':in_header=True
            elif t.type == 'thead_close':in_header=False
            elif t.type == 'tr_open':current=[]
            elif t.type == 'inline':current.append((self.inline(t.children),t.content))
            elif t.type == 'tr_close':
                rows.append(current)
                if in_header:header_count+=1
        n = len(rows[0]);assert all(len(r) == n for r in rows)
        weights = [math.sqrt(min(35,max(10,max(len(row[j][1]) for row in rows)))) for j in range(n)]
        total = sum(weights)
        # Paragraph columns wrap long headers/identifiers; hash cells permit
        # character-level breaks. The PDF keeps every row, with repeated headers.
        widths = [f'{w/total:.6f}\\dimexpr\\linewidth-{2*n}\\tabcolsep\\relax' for w in weights]
        cols = '@{}'+''.join(r'>{\raggedright\arraybackslash}p{'+w+'}' for w in widths)+'@{}'
        rowtex = lambda row:' & '.join(c[0] for c in row)+r' \\'+'\n'
        if len(rows)-header_count <= 3:
            # Small comparisons must not split their rows or detach the caption.
            # Large selection/result tables still use repeated longtable headers.
            out = [r'\par\medskip\noindent\begin{minipage}{\linewidth}',
                   r'\begingroup\small\setlength{\tabcolsep}{3pt}',
                   r'\begin{tabular}{'+cols+'}',r'\toprule']
            out.extend(rowtex(r) for r in rows[:header_count]);out.append(r'\midrule')
            out.extend(rowtex(r) for r in rows[header_count:])
            out.extend([r'\bottomrule',r'\end{tabular}',r'\endgroup'])
            if caption:out.append(r'\par\medskip '+caption)
            out.extend([r'\end{minipage}',r'\par\medskip'])
            self.table_count+=1
            return '\n'.join(out)+'\n'
        out = [r'\begingroup\small\setlength{\tabcolsep}{3pt}',r'\begin{longtable}{'+cols+'}',r'\toprule']
        out.extend(rowtex(r) for r in rows[:header_count]);out.extend([r'\midrule',r'\endfirsthead',r'\toprule'])
        out.extend(rowtex(r) for r in rows[:header_count]);out.extend([r'\midrule',r'\endhead'])
        out.extend(rowtex(r) for r in rows[header_count:]);out.extend([r'\bottomrule',r'\end{longtable}',r'\endgroup'])
        if caption:out.append(caption+'\n')
        self.table_count+=1
        return '\n'.join(out)+'\n'

    def figure(self,image,caption):
        relative = Path(image.attrGet('src'));source = self.source.parent/relative
        if source.suffix == '.svg':
            destination = self.output/'figures'/f'{source.stem}.pdf';destination.parent.mkdir(exist_ok=True)
            width,height=svg_pdf(source,destination)
        elif source.suffix in ['.png','.pdf']:
            destination=source;width,height=600,300
        else:raise ValueError(f'Unhandled image format: {source}')
        self.images.append({'source':str(source.relative_to(self.source.parent)),'source_sha256':sha(source),
                            'pdf':str(destination.relative_to(self.output)),'width_pt':width,'height_pt':height})
        # Wide vector figures get a dedicated landscape page so their original
        # axis/legend text is not shrunk to unreadable sizes in a review copy.
        path = destination.relative_to(self.output).as_posix()
        out = [r'\clearpage\begin{landscape}\begin{figure}[p]\centering',
               r'\includegraphics[width=\linewidth,height=.70\textheight,keepaspectratio]{'+path+'}']
        if caption:out.append(r'\caption*{'+caption+'}')
        out.extend([r'\end{figure}\end{landscape}\clearpage'])
        return '\n'.join(out)+'\n'

    def render(self,markdown):
        def protect(m):
            index=len(self.inline_math);self.inline_math.append(m[1]);return f'MATHPLACEHOLDER{index}END'
        superscript = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺','0123456789-+')
        def exponent(m):
            index=len(self.inline_math);self.inline_math.append('^{'+m[0].translate(superscript)+'}')
            return f'MATHPLACEHOLDER{index}END'
        markdown=re.sub(r'[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+',exponent,markdown)
        def transpose(m):
            index=len(self.inline_math);self.inline_math.append(r'^{\mathsf{T}}')
            return f'MATHPLACEHOLDER{index}END'
        markdown=re.sub('ᵀ',transpose,markdown)
        markdown=re.sub(r'\\\((.*?)\\\)',protect,markdown,flags=re.S)
        markdown=re.sub(r'\\\[\s*\n(.*?)\n\\\]',lambda m:'```tex-display\n'+m[1]+'\n```',markdown,flags=re.S)
        tokens=self.parser.parse(markdown);out=[PREAMBLE];i=0
        while i < len(tokens):
            t=tokens[i]
            if t.type == 'heading_open':
                content=self.inline(tokens[i+1].children)
                if t.tag == 'h1':out.extend([r'\hypersetup{pdftitle={'+content+'},pdfauthor={Prathmesh Lagdive, Suraj Damre, Vaibhav Aglave, Shriyash Shrikant Kurud},pdfsubject={Reproduction typesetting}}',r'\title{'+content+'}',r'\author{Prathmesh Lagdive \and Suraj Damre \and Vaibhav Aglave \and Shriyash Shrikant Kurud}\date{M. S. Bidve Engineering College, Latur, Maharashtra, India}\maketitle'])
                else:
                    if t.tag == 'h2' and tokens[i+1].content.startswith('Appendix A.'):out.append(r'\clearpage')
                    if t.tag == 'h2' and tokens[i+1].content.startswith('Appendix C.'):out.append(r'\clearpage\hypertarget{data-selection}{}')
                    level='section' if t.tag == 'h2' else 'subsection'
                    out.extend([r'\needspace{4\baselineskip}', '\\'+level+'*{'+content+'}',r'\addcontentsline{toc}{'+level+'}{'+content+'}'])
                i+=3;continue
            if t.type == 'table_open':
                end=i+1
                while tokens[end].type != 'table_close':end+=1
                caption=None;following=end+1;step=end+1
                while following<len(tokens) and tokens[following].type=='html_block' and tokens[following].content.lstrip().startswith('<!--'):
                    following+=1
                if following+2<len(tokens) and tokens[following].type=='paragraph_open' and tokens[following+1].type=='inline':
                    children=tokens[following+1].children or []
                    plain=''.join(x.content for x in children if x.type in ['text','code_inline'])
                    if re.match(r'^Table\s+[A-F]?\d+\.',plain):
                        caption=self.inline(children);step=following+3
                out.append(self.table(tokens[i+1:end],caption));i=step;continue
            if t.type == 'paragraph_open' and i+1 < len(tokens) and tokens[i+1].type == 'inline':
                children=tokens[i+1].children or [];images=[x for x in children if x.type == 'image']
                if images:
                    assert len(images) == 1 and all(x.type in ['image','softbreak'] for x in children)
                    caption=None;step=3
                    if i+4 < len(tokens) and tokens[i+3].type == 'paragraph_open' and tokens[i+4].type == 'inline':
                        plain=''.join(x.content for x in tokens[i+4].children or [] if x.type in ['text','code_inline'])
                        if re.match(r'^Figure\s+[A-F]?\d+\.',plain):
                            caption=self.inline(tokens[i+4].children);step=6
                    out.append(self.figure(images[0],caption));i+=step;continue
                if i+3 < len(tokens) and tokens[i+3].type in ['ordered_list_open','bullet_list_open']:
                    out.append(r'\needspace{6\baselineskip}')
                out.append(self.inline(children)+'\n\n');i+=3;continue
            if t.type == 'fence':
                if t.info == 'tex-display':out.append(r'\['+'\n'+t.content+r'\]'+'\n');self.display_count+=1
                else:out.append(r'\begin{verbatim}'+'\n'+t.content+r'\end{verbatim}'+'\n')
            elif t.type == 'ordered_list_open':out.append(r'\begin{enumerate}')
            elif t.type == 'ordered_list_close':out.append(r'\end{enumerate}')
            elif t.type == 'bullet_list_open':out.append(r'\begin{itemize}')
            elif t.type == 'bullet_list_close':out.append(r'\end{itemize}')
            elif t.type == 'list_item_open':out.append(r'\item ')
            elif t.type == 'list_item_close':out.append('\n')
            elif t.type == 'html_block':
                if not t.content.lstrip().startswith('<!--'):raise ValueError(f'Unhandled HTML block: {t.content}')
            elif t.type in ['paragraph_close','blockquote_open','blockquote_close']:pass
            elif t.type == 'hr':out.append(r'\par\medskip\hrule\medskip')
            elif t.type == 'inline':out.append(self.inline(t.children))
            else:raise ValueError(f'Unhandled block token {t.type}')
            i+=1
        out.append(r'\end{document}'+'\n')
        result='\n'.join(out)
        if 'MATHPLACEHOLDER' in result:
            raise AssertionError('Internal math placeholder leaked into generated TeX')
        return result


def render(report):
    source = report / 'PAPER.md'
    output = report / 'pdf'
    output.mkdir()
    manuscript = source.read_text(encoding='utf-8')
    supplement = (report / 'DATA_SELECTION.md').read_text(encoding='utf-8').split('\n', 1)[1]
    supplement = supplement.replace('\n## ', '\n### ')
    manuscript = manuscript.replace(
        '\n## References', '\n## Appendix C. Data-selection supplement\n' +
        supplement + '\n## References', 1)
    renderer = Renderer(source, output)
    target = output / 'manuscript.tex'
    target.write_text(renderer.render(manuscript), encoding='utf-8')
    if renderer.display_count != len(re.findall(r'(?m)^\\\[', manuscript)):
        raise ValueError('A display equation was lost in Markdown conversion')
    with tempfile.TemporaryDirectory(prefix='routing-paper-tex-') as cache:
        env = dict(os.environ, TEXMFVAR=str(Path(cache) / 'var'), TEXMFCACHE=str(Path(cache) / 'cache'))
        for _ in range(2):
            process = subprocess.run(
                ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', target.name],
                cwd=output, env=env, capture_output=True, text=True,
            )
            if process.returncode:
                raise RuntimeError(process.stdout[-4000:] + process.stderr)
