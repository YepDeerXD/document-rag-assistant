"""Compose independent facets without discarding already verified formulations."""
import re

from answering import AnswerError, _normalize, validate_answer, claim_proofs
from pdf_readability import answer_text
from bundled_answer import answer_bundle, prepare_obligations, relevant_claim
from condition_obligations import condition_covered
from evidence_bundles import evidence_bundle
from ollama_client import OllamaError,GenerationMeter
from pdf_answer import RECORD_ID, enumeration_count
from pdf_context import page_key,page_regions
from structured_answer import merge_parts


def materialize_sources(client,model,question,part,pool,anchors,*,max_chars=6500,max_sources=10):
    """Audit oversized source units locally, preserving retrieved addresses first."""
    size=sum(len(r['text']) for r in pool)
    if size<=max_chars and len(pool)<=max_sources:
        return pool,dict(limited=False,pruned=0,chars=size,source_count=len(pool))
    protected={r['id'] for r in pool if r.get('reference_condition')}
    protected.update(r['reference_parent_id'] for r in pool if r.get('reference_parent_id'))
    for r in pool:
        if any(page_key(r)==page_key(anchor) and
               (_normalize(r['text']) in _normalize(anchor['text']) or
                _normalize(anchor['text']) in _normalize(r['text']))
               for anchor in anchors if anchor.get('_anchor_role','primary')=='primary'):
            protected.add(r['id'])
    relevant=[];pruned=0
    for r in pool:
        if r['id'] in protected or relevant_claim(client,model,question,part,r['text']):relevant.append(r)
        else:pruned+=1
    output=[];size=0;limited=False
    for r in sorted(relevant,key=lambda row:row['id'] not in protected):
        if len(output)>=max_sources or size+len(r['text'])>max_chars:
            limited=True;continue
        size+=len(r['text']);output.append(r)
    ids={r['id'] for r in output}
    bound=[r for r in output if not r.get('reference_parent_id') or r['reference_parent_id'] in ids]
    limited=limited or len(bound)!=len(output)
    return bound,dict(limited=limited,pruned=pruned,chars=sum(len(r['text']) for r in bound),source_count=len(bound))


def compose_bundle_parts(chunks,client,model,question,parts,contexts):
    client=GenerationMeter(client)
    replies=[];details=[];calls=0
    for index,(part,previous) in enumerate(parts):
        # Indexed keys prevent identical sub-question text from overwriting
        # a distinct source-owned part context. Retain legacy string keys for
        # external deterministic test callers.
        candidates=contexts.get((index,part),contexts.get(part,[]))
        requested={x.casefold() for x in RECORD_ID.findall(part) if any(c.isdigit() for c in x)}
        if requested and not any(any(x in (r.get('source','')+' '+r['text']).casefold() for x in requested)
                                 for r in candidates):
            replies.append((part,previous));details.append(dict(part=part,path='identifier_guard'));continue
        primary=[c for c in previous['claims'] if c.get('origin')!='qualification'] or previous['claims']
        by_source={r['id']:r for r in previous['sources']}
        proofs=[p for c in primary for p in claim_proofs(c)]
        keys={page_key(by_source[p['source_id']]) for p in proofs}
        scoped=[r for r in chunks if page_key(r) in keys]
        regions=page_regions(scoped,scoped)
        unbound=any(not any(page_key(row)==page_key(by_source[p['source_id']]) and
            _normalize(p['quote']) in _normalize(regions.get(row['chunk_id'],(row['text'],[]))[0])
            for row in scoped) for p in proofs)
        if unbound:
            replies.append((part,dict(status='evidence',claims=[],sources=[],
                           text='Цитаты не удалось подтвердить по текущей версии документа.')))
            details.append(dict(part=part,path='unbound'));continue
        anchors=[dict(by_source[p['source_id']],text=p['quote'],_anchor_role='primary') for p in proofs]
        for c in previous['claims']:
            if c in primary:continue
            if not any(_normalize(c['quote']) in _normalize(p['quote']) or
                       _normalize(p['quote']) in _normalize(c['quote']) for p in primary):
                anchors.append(dict(by_source[c['source_id']],text=c['quote'],_anchor_role='supplement'))
        if not anchors:
            anchors.extend(candidates[:2])
        elif candidates and re.match(r'^\d+(?:\.\d+){2,}\.\s',candidates[0]['text']):
            anchors.append(candidates[0])
        evidence,info=evidence_bundle(anchors,chunks,max_chars=100000,max_sources=100)
        baseline=[c['text'] for c in primary]
        trace=dict(part=part,evidence=evidence,baseline=baseline,diagnostics=info)
        details.append(trace)
        if not evidence:
            replies.append((part,dict(status='evidence',claims=[],sources=[],
                           text='Не удалось подтвердить привязку найденного текста к текущей версии документа.')))
            trace['path']='unbound';continue
        count=enumeration_count(part)
        if (count and previous['status']=='answered' and len(primary)==count
                and len({(page_key(by_source[c['source_id']]),_normalize(c['quote'])) for c in primary})==1):
            replies.append((part,previous));trace['path']='verified_inventory';continue
        try:
            evidence,materialized=materialize_sources(client,model,question,part,evidence,anchors)
            info=dict(info,**{k:v for k,v in materialized.items() if k!='limited'},
                      limited=info['limited'] or materialized['limited'])
            trace['evidence']=evidence;trace['diagnostics']=info
            obligations,used=prepare_obligations(client,model,question,part,evidence);calls+=used
            trace['obligations']=obligations
            candidate_claims=[dict(c,text=answer_text(c['text'],question)) for c in primary]
            readable=bool(candidate_claims) and all(re.match(r'^[А-ЯЁA-Z]',c['text'])
                and c['text'].endswith(('.', '!', '?')) for c in candidate_claims)
            if previous['status']=='answered' and readable and not info['limited']:
                candidate=validate_answer(dict(status='answered',claims=candidate_claims),previous['sources'],max_claims=16)
                complete=not any(r.get('limited') for r in obligations)
                for obligation in obligations:
                    calls+=1
                    if not condition_covered(client,model,obligation['quote'],candidate['text']):
                        complete=False
                if complete:
                    replies.append((part,dict(candidate,bundle_review='preserved')))
                    trace['path']='preserved';continue
            reply,used=answer_bundle(client,model,question,part,evidence,baseline=baseline,
                                     limited=info['limited'],prepared=obligations)
            calls+=used;replies.append((part,reply));trace['path']='synthesis'
        except (AnswerError,OllamaError):
            replies.append((part,dict(status='evidence',claims=[],sources=evidence,
                           text='Найдены материалы, но проверить условия ответа не удалось.')))
            trace['path']='unconfirmed'
    result=replies[0][1] if len(replies)==1 else merge_parts(replies,answer_mode='automatic')
    result['composition']='source_units'
    result['part_statuses']=[reply['status'] for _,reply in replies]
    return result,client.count,details
