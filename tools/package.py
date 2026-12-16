"""Build a source-only snapshot without staging, modifying or publishing the project."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
JOBS = ('training','inference')
MODELS = ('ising','potts')
NOTEBOOKS = [f'{job}/{family}_{job}.ipynb' for job in JOBS for family in MODELS]
NOTEBOOKS.append('plotting/CatFlow_paper_results.ipynb')


def paths():
    """Return the sorted project-relative paths allowed in a source-only release."""
    allowed = ['README.md','.gitignore','LICENSE','CITATION.cff','environment.yml',
               'plotting/plotting_config.py','tools/package.py','tools/smoke_test.py',
               *NOTEBOOKS]
    for name in ('LICENSE','SOURCE.txt','git_HEAD.txt'):
        allowed.append('src/Potts_model/third_party/Lattice-Field-MCMC-GPU/'+name)
    for folder,pattern in [('src','**/*.py'),('tests','test_*.py')]:
        for path in (ROOT/folder).glob(pattern):
            rel = path.relative_to(ROOT)
            if not any(x.startswith('.') or x=='__pycache__' for x in rel.parts):
                allowed.append(rel.as_posix())
    return sorted(set(allowed))


def source_only(rel):
    """Return sanitized UTF-8 bytes for project file rel, stripping outputs from notebooks."""
    path = ROOT/rel
    if not path.is_file() or path.resolve()!=path:
        raise ValueError(f'Expected a regular source file, without symlinks: {rel}')
    if rel in NOTEBOOKS:
        import nbformat
        src = nbformat.read(path,as_version=4)
        clean = nbformat.v4.new_notebook(metadata=dict(
            kernelspec=dict(name='python3',display_name='Python 3',language='python')))
        for cell in src.cells:
            if cell.get('attachments'):
                raise ValueError(f'Remove embedded attachments from {rel} before exporting')
            if cell.cell_type=='code':
                parsed = nbformat.v4.new_code_cell(cell.source)
            elif cell.cell_type=='markdown':
                parsed = nbformat.v4.new_markdown_cell(cell.source)
            else:
                raise ValueError(f'Unsupported notebook cell type in {rel}')
            if cell.cell_type == 'code' and 'parameters' in cell.metadata.get('tags', []):
                parsed.metadata['tags'] = ['parameters']
            if 'id' in cell:
                parsed['id'] = cell.id
            clean.cells.append(parsed)
        nbformat.validate(clean)
        content = nbformat.writes(clean)+'\n'
    else:
        content = path.read_text(encoding='utf-8')
    if any(marker in content for marker in ('data:'+'image/png;base64,','data:'+'image/jpeg;base64,',
                                            '/Us'+'ers/', '/ho'+'me/', 'PRIVATE '+'KEY-----')):
        raise ValueError(f'Inspect potentially embedded data, local path or secret in {rel}')
    return content.encode('utf-8')


def main():
    """Parse the requested output path and write a source-only ZIP archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'dist/CatFlow_GitHub.zip')
    target = parser.parse_args().output
    if target.suffix!='.zip' or target.exists() or target.is_symlink():
        raise FileExistsError('Choose a new .zip destination')
    sources = {rel:source_only(rel) for rel in paths()}
    target.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(target,'x',compression=ZIP_DEFLATED) as archive:
        for rel,data in sources.items():
            archive.writestr('CatFlow_GitHub/'+rel,data)
    print(f'Wrote {len(sources)} source files to {target}')


if __name__=='__main__':
    main()
