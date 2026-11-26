"""Source-bound dependency graph; structural relations are not semantic truth.

Built from the authorized, current-version chunks supplied by the caller.
No storage mutation, model call, inferred category or global document access.
"""
from dataclasses import dataclass
import hashlib
import re

from answering import _normalize,canonical_cover,AnswerError
from evidence_bundles import scoped_passages,references
from pdf_context import SENTENCES,page_key
from condition_obligations import condition_records,TIME_LIMIT
from pdf_readability import clean_pdf_text
from rule_fidelity import explicit_amounts


ITEM = re.compile(r'^(?:(?P<item>\d{1,3}|[а-яёa-z])[)]|[•·▪●–—-])\s+',re.I)
HEADING = re.compile(r'^\d{1,3}(?:\.\d{1,3}){0,3}\.\s+')
ABBREVIATIONS = {'г','гг','ст','ч','п','пп','им','рис','табл','др','т.д','т.п'}
FIRST_PARAGRAPH=re.compile(r'\b(?:абзаца?\s+первого|первого\s+абзаца?)\b.{0,70}\bнастоящего\s+пункта\b',re.I)
DEMONSTRATIVE=re.compile(r'^(?:такой|такая|такое|такие|таких|такого|такую|этот|эта|это|эти|указанный|указанная|указанные|сделать так|сделать это)\b',re.I)


def source_sentences(text):
    start=0
    for boundary in SENTENCES.finditer(text):
        token=re.search(r'([а-яёa-z]+(?:\.[а-яёa-z]+)*)\.$',text[:boundary.start()],re.I)
        if token and token[1].casefold() in ABBREVIATIONS:continue
        yield text[start:boundary.start()].strip();start=boundary.end()
    if text[start:].strip():yield text[start:].strip()


@dataclass(frozen=True)
class SourceNode:
    id: str
    text: str
    kind: str
    section: str | None
    source: dict
    item: str | None = None


@dataclass(frozen=True)
class SourceFrame:
    """Complete means known dependencies fit; it is not semantic answer coverage."""
    nodes: tuple[SourceNode,...]
    required_ids: tuple[str,...]
    complete: bool
    omitted_ids: tuple[str,...]
    unresolved_references: tuple[str,...]


class SourceStructure:
    def __init__(self,chunks):
        self.nodes={};self.dependencies={};self.members={};self.leaders={}
        self.qualifications=set();paragraphs={};self.condition_operators={}
        self.qualification_owners={}
        self.eligibility_scopes={}
        self.paragraphs=paragraphs
        groups={}
        for row in chunks:
            key=page_key(row)
            if key and key[1]:groups.setdefault(key[:2],[]).append(row)
        for document,rows in groups.items():
            rows.sort(key=lambda r:(int(r['location'][5:]),(r.get('segments') or [{}])[0].get('start_char',0)))
            blocks,_=scoped_passages(rows)
            previous=None;leader=None;active_section=None
            for source,passage,section in blocks:
                block_ids=[]
                if section!=active_section:
                    leader=None;active_section=section
                continued=(previous and previous.section==section and
                    int(source['location'][5:])==int(previous.source['location'][5:])+1
                    and not previous.text.endswith(('.', '!', '?', ':', ';')) and not HEADING.match(passage))
                if not ITEM.match(passage) and not passage.endswith(':') and not continued:
                    leader=None
                for text in source_sentences(passage):
                    text=text.strip()
                    if len(text)<8 or _normalize(text) not in _normalize(source['text']):continue
                    item=ITEM.match(text)
                    kind='item' if item else 'leader' if text.endswith(':') else 'sentence'
                    ident=hashlib.sha256(repr((document,source['location'],section,_normalize(text))).encode()).hexdigest()[:24]
                    if ident in self.nodes:continue
                    node=SourceNode(ident,text,kind,section,source,item['item'] if item else None)
                    block_ids.append(ident)
                    self.nodes[ident]=node;self.dependencies[ident]=set()
                    if (previous and section is not None and previous.section==section and
                            (DEMONSTRATIVE.search(text) or re.search(r'\b(?:такой|такая|такое|такие|таких|такого|такую|указанные|указанных)\b',text[:120],re.I))):
                        self.dependencies[ident].add(previous.id)
                        if DEMONSTRATIVE.search(text) and TIME_LIMIT.search(text):
                            self.dependencies[previous.id].add(ident)
                            self.qualifications.add(ident)
                            self.qualification_owners.setdefault(ident,set()).add(previous.id)
                    if (previous and previous.section==section and re.match(r'^(?:При этом\s+)?досроч',clean_pdf_text(text),re.I)
                            and re.search(r'\b(?:не менее|не более|до истечения|в течение|срок)\b',previous.text,re.I)):
                        self.dependencies[ident].add(previous.id)
                        self.dependencies[previous.id].add(ident)
                        self.qualifications.add(ident)
                        self.qualification_owners.setdefault(ident,set()).add(previous.id)
                    if previous and previous.kind=='leader' and previous.section==section and kind=='sentence':
                        self.dependencies[ident].add(previous.id)
                        self.dependencies[previous.id].add(ident)
                    if kind=='leader':leader=ident
                    elif item and leader:
                        self.dependencies[ident].add(leader)
                        self.members.setdefault(leader,set()).add(ident)
                        self.leaders[ident]=leader
                    if (previous and previous.section==section and page_key(previous.source)[:2]==document
                            and int(source['location'][5:])==int(previous.source['location'][5:])+1
                            and not previous.text.endswith(('.', '!', '?', ':', ';')) and not HEADING.match(text)):
                        self.dependencies[ident].add(previous.id)
                        self.dependencies[previous.id].add(ident)
                    for record in condition_records(text):
                        clause=record['quote']
                        child_id=hashlib.sha256((ident+'\0'+_normalize(clause)).encode()).hexdigest()[:24]
                        self.nodes[child_id]=SourceNode(child_id,clause,'condition',section,source)
                        self.condition_operators[child_id]=record.get('operator','condition')
                        self.dependencies[child_id]={ident}
                        self.dependencies[ident].add(child_id)
                    previous=node
                if block_ids:paragraphs.setdefault((document,section),[]).append(block_ids)
        scoped={}
        for node in self.nodes.values():
            if node.kind!='condition' and node.section:
                scoped.setdefault((page_key(node.source)[:2],node.section),[]).append(node)
        time_units={'quarter','month','year','week','day','working_day','calendar_day','hour','minute'}
        for nodes in scoped.values():
            for index,node in enumerate(nodes):
                view=clean_pdf_text(node.text)
                if index and re.match(r'^(?:они|он|она|оно)\b',view,re.I):
                    previous=nodes[index-1]
                    if re.search(r'предусмотрен[а-яё]*\s+исключени[а-яё]*',clean_pdf_text(previous.text),re.I):
                        self.dependencies[node.id].add(previous.id)
                        self.dependencies[previous.id].add(node.id)
                        match=re.search(r',?\s*предусмотрен[а-яё]*\s+исключени[а-яё]*',previous.text,re.I)
                        group=previous.text[:match.start()].strip(' ,.') if match else previous.text
                        group=re.sub(r'^Для\s+','',group,flags=re.I)
                        self.eligibility_scopes[previous.id]=(node.id,group)
                if re.search(r'\bне дожидаясь\s+истечения\b',view,re.I):
                    amounts={pair for pair in explicit_amounts(view) if pair[0] in time_units}
                    owners=[p for p in nodes[:index] if re.search(r'\b(?:не менее|не более)\b',clean_pdf_text(p.text),re.I)
                            and amounts & explicit_amounts(clean_pdf_text(p.text))]
                    if len(owners)==1:
                        owner=owners[0]
                        self.dependencies[node.id].add(owner.id)
                        self.dependencies[owner.id].add(node.id)
                        self.qualifications.add(node.id)
                        self.qualification_owners.setdefault(node.id,set()).add(owner.id)
        for node in tuple(self.nodes.values()):
            if node.kind=='condition' or not node.section or not FIRST_PARAGRAPH.search(node.text):continue
            blocks=paragraphs.get((page_key(node.source)[:2],node.section),[])
            if not blocks:continue
            for ident in blocks[0]:
                if ident==node.id:continue
                self.dependencies[node.id].add(ident)
                if re.search(r'\b(?:не распространя[а-яё]*|не применя[а-яё]*|за исключением)\b',node.text,re.I):
                    self.dependencies[ident].add(node.id)
                    self.qualifications.add(node.id)
                    self.qualification_owners.setdefault(node.id,set()).add(ident)
        # A numbered subpoint can be an item of its parent's explicit list.
        # Bind only an unambiguous colon-led parent in the same document/version,
        # never arbitrary preceding siblings or another appendix namespace.
        for node in tuple(self.nodes.values()):
            if node.kind=='condition' or not node.section or '.' not in node.section:continue
            parent=node.section.rsplit('.',1)[0]
            leaders=[p for p in self.nodes.values() if p.kind=='leader' and p.section==parent
                     and page_key(p.source)[:2]==page_key(node.source)[:2]]
            if len(leaders)==1:
                leader=leaders[0]
                self.dependencies[node.id].add(leader.id)
                self.members.setdefault(leader.id,set()).add(node.id)
                self.leaders[node.id]=leader.id

    def find(self,anchor):
        """A page/version/quote address cannot bind a foreign or stale source."""
        key=page_key(anchor);needle=_normalize(anchor['text'])
        return tuple(n.id for n in self.nodes.values() if n.kind!='condition' and page_key(n.source)==key
                     and (needle in _normalize(n.text) or _normalize(n.text) in needle))

    def _references(self,node):
        wanted=references(node.text);resolved=set();unresolved=[]
        document=page_key(node.source)[:2]
        for target,children in wanted.items():
            pool=[n for n in self.nodes.values() if n.kind!='condition' and page_key(n.source)[:2]==document
                  and n.section and (n.section==target or n.section.endswith('::'+target))]
            scopes={n.section for n in pool}
            namespace=node.section.split('::')[0] if node.section and '::' in node.section else None
            scoped=(namespace+'::'+target) if namespace else None
            if scoped in scopes:pool=[n for n in pool if n.section==scoped]
            elif target in scopes:pool=[n for n in pool if n.section==target]
            elif len(scopes)!=1:unresolved.append(target);continue
            if not pool:unresolved.append(target);continue
            if children is None:resolved.update(n.id for n in pool)
            else:
                found={n.item for n in pool if n.kind=='item' and n.item in children}
                if found!=children:unresolved.append(target)
                resolved.update(n.id for n in pool if n.item in children)
        return resolved,unresolved

    def frame(self,anchors,*,include_siblings=False,max_chars=6500,follow_references=True):
        initial=set(i for anchor in anchors for i in self.find(anchor));wanted=set(initial)
        if include_siblings:
            leaders={self.leaders[i] for i in initial if i in self.leaders}
            leaders.update(i for i in initial if i in self.members)
            wanted.update(child for leader in leaders for child in self.members.get(leader,()))
        queue=list(wanted);visited=set();unresolved=[]
        while queue:
            ident=queue.pop()
            if ident in visited:continue
            visited.add(ident)
            dependencies=set(self.dependencies.get(ident,()))
            if self.nodes[ident].kind=='item' and ident not in self.leaders:
                unresolved.append('list_parent:'+ident)
            if follow_references and self.nodes[ident].kind!='condition':
                linked,missing=self._references(self.nodes[ident]);dependencies.update(linked);unresolved.extend(missing)
            wanted.update(dependencies);queue.extend(dependencies-visited)
        # A parent sentence already physically contains its condition. Retain
        # the condition ID as an obligation, without sending duplicate text.
        candidates=[self.nodes[i] for i in wanted if self.nodes[i].kind!='condition']
        candidates.sort(key=lambda n:(page_key(n.source)[:2],int(n.source['location'][5:]),
                                      _normalize(n.source['text']).find(_normalize(n.text))))
        selected=[];omitted=[];size=0
        for node in candidates:
            if size+len(node.text)>max_chars:omitted.append(node.id)
            else:selected.append(node);size+=len(node.text)
        complete=bool(initial) and not omitted and not unresolved
        return SourceFrame(tuple(selected),tuple(sorted(wanted)),complete,tuple(omitted),tuple(sorted(set(unresolved))))


def structural_candidates(results,chunks,*,whole_document=False):
    """Offer dependency-complete units for reranking; ranking hints are not proofs."""
    pages={page_key(r) for r in results if page_key(r)}
    documents={key[:2] for key in pages}
    graph=SourceStructure([r for r in chunks if (key:=page_key(r)) and key[:2] in documents])
    output=[];seen=set()
    for node in graph.nodes.values():
        if node.kind=='condition' or (not whole_document and page_key(node.source) not in pages):continue
        frame=graph.frame([dict(node.source,text=node.text)],include_siblings=node.kind=='leader')
        native=graph.frame([dict(node.source,text=node.text)],include_siblings=node.kind=='leader',follow_references=False)
        if not frame.nodes or not frame.complete:continue
        native_ids={n.id for n in native.nodes}
        grouped={}
        for part in frame.nodes:grouped.setdefault((page_key(part.source),part.id not in native_ids),[]).append(part)
        pieces=[]
        try:
            for key,members in grouped.items():
                source=members[0].source
                packed=[]
                for member in members:
                    try:canonical_cover(source['text'],[n.text for n in [*packed,member]])
                    except AnswerError:
                        if not packed:raise
                        quote=canonical_cover(source['text'],[n.text for n in packed])
                        pieces.append((key[0],source,quote,'referenced_definition' if key[1] else 'native'))
                        packed=[]
                    packed.append(member)
                if packed:
                    quote=canonical_cover(source['text'],[n.text for n in packed])
                    pieces.append((key[0],source,quote,'referenced_definition' if key[1] else 'native'))
        except AnswerError:continue
        primary=next((r for r in pieces if r[0]==page_key(node.source) and r[3]=='native'),None)
        if primary is None:continue
        paragraphs=graph.paragraphs.get((page_key(node.source)[:2],node.section),[]) if node.section else []
        if paragraphs and len(pieces)<4:
            first=[]
            for ident in paragraphs[0]:
                if ident in native_ids:break
                first.append(graph.nodes[ident])
            # Scope helps resolve participants, never supplies extra intrinsic
            # conditions for a later rule in the same numbered provision.
            if first and len({page_key(n.source) for n in first})==1:
                try:
                    quote=canonical_cover(first[0].source['text'],[n.text for n in first])
                    if not any(_normalize(quote) in _normalize(p[2]) for p in pieces):
                        pieces.append((page_key(first[0].source),first[0].source,quote,'participant_scope'))
                except AnswerError:pass
        key=(primary[0],_normalize(primary[2]),tuple((r[0],_normalize(r[2])) for r in pieces))
        if key in seen:continue
        seen.add(key)
        requirements=[graph.nodes[i] for i in native.required_ids if graph.nodes[i].kind=='condition']
        obligations=[]
        for r in requirements:
            owners=graph.dependencies[r.id]
            owner=next(iter(owners))
            bound=graph.qualification_owners.get(owner,{owner}) if graph.condition_operators.get(r.id)=='time_qualification' else owners
            obligations.append(dict(kind=graph.condition_operators.get(r.id,'condition'),text=r.text,rule_ids=sorted(bound)))
        obligations.extend(dict(kind='qualification',text=r.text,rule_ids=sorted(graph.qualification_owners.get(r.id,{node.id})))
                           for r in native.nodes if r.id in graph.qualifications)
        obligations.extend(dict(kind='eligibility_scope',text=graph.eligibility_scopes[r.id][1],
                                rule_ids=[graph.eligibility_scopes[r.id][0]])
                           for r in native.nodes if r.id in graph.eligibility_scopes)
        if node.kind=='leader':
            obligations.extend(dict(kind='list_member',text=r.text,rule_ids=[node.id]) for r in native.nodes
                               if r.id in graph.members.get(node.id,set()))
        else:
            obligations.extend(dict(kind='list_scope',text=r.text,rule_ids=[node.id]) for r in native.nodes if r.kind=='leader')
        definitions={}
        for part in frame.nodes:
            if part.id not in native_ids:definitions.setdefault(part.section,[]).append(part.text)
        obligations.extend(dict(kind='referenced_definition',text=' '.join(texts),rule_ids=[node.id]) for texts in definitions.values())
        distinct={}
        for obligation in obligations:distinct.setdefault((_normalize(obligation['text']),tuple(obligation['rule_ids'])),obligation)
        obligations=list(distinct.values())
        owner_ids={node.id}|{i for o in obligations for i in o['rule_ids']}
        governing=graph.nodes[graph.leaders[node.id]] if node.id in graph.leaders else node
        if node.id in graph.qualification_owners:
            governing=next((n for n in native.nodes if n.id in graph.qualification_owners[node.id]),governing)
        owner_ids.add(governing.id)
        owner_rules={i:graph.nodes[i].text for i in sorted(owner_ids)}
        output.append(dict(source=primary[1],quote=primary[2],
            contexts=[dict(source=r[1],quote=r[2],relation=r[3]) for r in pieces if r is not primary],
            constraints=[dict(location=r.source['location'],text=r.text) for r in requirements],
            obligations=obligations,unit_id=node.id,
            owner_rules=owner_rules,
            governing_rule=governing.text,
            selection_details=[n.text for n in native.nodes if n.id!=governing.id],
            rank_text='\n'.join([node.section or '',*(n.text for n in native.nodes)])))
    return output
