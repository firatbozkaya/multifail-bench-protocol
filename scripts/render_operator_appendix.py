"""Typeset every frozen operator without repeating each parameter name three times."""
import hashlib
import json
from pathlib import Path

import yaml


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def escape(value):
    return str(value).replace('&',r'\&').replace('_',r'\_').replace('%',r'\%')


def render(spec):
    profiles={code:p for group in spec['groups'].values() for code,p in group['profiles'].items()}
    assert len(profiles)==40
    columns=r'@{}>{\raggedright\arraybackslash}p{.075\linewidth}>{\raggedright\arraybackslash}p{.29\linewidth}>{\raggedright\arraybackslash}p{\dimexpr.635\linewidth-4\tabcolsep\relax}@{}'
    def start(caption,label,head):
        selected_columns=columns if label=='tab:operator_base' else columns.replace(r'.29\linewidth',r'.69\linewidth').replace(r'.635\linewidth',r'.235\linewidth')
        return (r'\begin{longtable}{'+selected_columns+'}\n'+r'\caption{'+caption+r'}\label{'+label+r'}\\'+'\n'+
                r'\toprule '+head+r' \\ \midrule\endfirsthead'+'\n'+
                r'\multicolumn{3}{@{}l}{\tablename\ \thetable\ (continued)}\\'+'\n'+
                r'\toprule '+head+r' \\ \midrule\endhead'+'\n'+
                r'\midrule\multicolumn{3}{r@{}}{Continued on next page}\\\endfoot'+'\n'+
                r'\bottomrule\endlastfoot'+'\n')
    text=start('Frozen base operators. Parenthesized values follow severity 1, 2, 3; binary dropout has only setting 1. Keys are exact implementation names.','tab:operator_base','Code & Operator & Parameter values')
    for prefix,title in [('R','Visible-image appearance'),('T','Thermal-image artifacts'),('S','Availability and alignment')]:
        text+=r'\multicolumn{3}{@{}l}{\textbf{'+title+r'}}\\\addlinespace[2pt]'+'\n'
        for code,p in profiles.items():
            if not code.startswith(prefix):continue
            levels=p['severities'];keys=list(levels[1])
            assert all(list(levels[s])==keys for s in levels)
            values=[]
            for key in keys:
                points=[levels[s][key] for s in sorted(levels)]
                value='('+', '.join(str(x) for x in points)+')' if len(points)>1 else str(points[0])
                values.append(r'\texttt{'+escape(key)+'}: '+escape(value))
            text+=escape(code)+' & '+escape(p['name'])+' & '+r'\newline '.join(values)+r' \\ \addlinespace[3pt]'+'\n'
    text+=r'\end{longtable}'+'\n\n'
    text+=start('Frozen two-component compositions. Apply components in the listed order at the compound severity; a binary component retains setting 1.','tab:operator_compounds','Code & Composition & Ordered components')
    for code,p in profiles.items():
        if 'components' in p:
            text+=escape(code)+' & '+escape(p['name'])+' & '+r' $\rightarrow$ '.join(escape(c) for c in p['components'])+r' \\ \addlinespace[3pt]'+'\n'
    text+=r'\end{longtable}'+'\n'
    return text,profiles


def main():
    source=Path('configs/corruption_spec_v1.yaml')
    spec=yaml.safe_load(source.read_text())
    text,profiles=render(spec)
    output=Path('paper_archive/formatted_operator_inventory.tex');output.write_text(text)
    Path('paper_archive/operator_layout.json').write_text(json.dumps(dict(status='EXACT_FROZEN_PARAMETER_RELAYOUT',
        spec_sha256=sha(source),generator_sha256=sha(__file__),source_version=spec['version'],profiles=profiles,
        binary_settings={c:list(p['severities']) for c,p in profiles.items() if p.get('binary_only')},
        outputs={output.name:sha(output)}),indent=2)+'\n')
    print('Formatted all',len(profiles),'profiles from unchanged specification')


if __name__=='__main__':main()
