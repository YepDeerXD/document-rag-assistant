"""High-precision literal state clashes; no domain-specific categories or antonym lists."""
from functools import lru_cache
import re

from document_navigation import _morph

COPULA={'носить','являться','иметь','считаться','признаваться','быть'}
RELATION_NOUNS={'характер','свойство','статус','вид'}
PROPERTY_POS={'ADJF','ADJS','ADVB'}


@lru_cache(maxsize=4096)
def properties(word):
    parsed=_morph().parse(word.casefold())[0]
    if parsed.tag.POS not in PROPERTY_POS or 'Apro' in parsed.tag:return frozenset()
    result={parsed.normal_form}
    if parsed.tag.POS=='ADVB' and word.casefold().endswith('о'):
        for ending in ('ый','ий','ой'):
            for candidate in _morph().parse(word[:-1]+ending):
                if candidate.is_known and candidate.tag.POS=='ADJF':result.add(candidate.normal_form)
    return frozenset(result)


def state_polarities(text):
    tokens=re.findall(r'[А-ЯЁа-яё]+|[,;.!?]',text.casefold())
    negative=set()
    for i,token in enumerate(tokens):
        if token!='не' or i+1>=len(tokens):continue
        if properties(tokens[i+1]):negative.add(i+1);continue
        if _morph().parse(tokens[i+1])[0].normal_form not in COPULA:continue
        for index in range(i+2,min(i+6,len(tokens))):
            word=tokens[index]
            if word in ',;.!?':break
            if properties(word):negative.add(index);break
            parsed=_morph().parse(word)[0]
            if parsed.tag.POS=='PREP' or parsed.tag.POS=='NOUN' and parsed.normal_form not in RELATION_NOUNS:break
    positive,negated=set(),set()
    for i,token in enumerate(tokens):
        (negated if i in negative else positive).update(properties(token))
    return positive-negated,negated-positive


def contradicts_assumed_state(question,condition):
    # Alternatives and comparison questions do not assert a single state.
    if re.search(r'\b(?:или|либо|сравни[а-я]*|сопостав[а-я]*|отлич[а-я]*|разниц[а-я]*)\b',question,re.I):return False
    marker=re.search(r'\bли\b',question,re.I)
    assumed=question
    if marker:
        before=re.findall(r'[А-ЯЁа-яё]+',question[:marker.start()])
        if any(_morph().parse(word)[0].normal_form in COPULA for word in before[-3:]):return False
        assumed=question[marker.end():]
        # Infinitival complements describe the queried outcome, not a given state.
        for match in re.finditer(r'[А-ЯЁа-яё]+',assumed):
            if _morph().parse(match[0])[0].tag.POS=='INFN':
                assumed=assumed[:match.start()];break
    positive,negative=state_polarities(assumed)
    condition_positive,condition_negative=state_polarities(condition)
    return bool(positive & condition_negative or negative & condition_positive)
