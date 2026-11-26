"""Conservative display/model-view repairs; canonical source quotations stay intact."""
from functools import lru_cache
import re

from document_navigation import _morph,terms


@lru_cache(maxsize=8192)
def known(word):
    return any(p.is_known for p in _morph().parse(word.casefold()))


@lru_cache(maxsize=8192)
def dictionary_or_known_prefix(word):
    allowed={'DictionaryAnalyzer','KnownPrefixAnalyzer'}
    return any(p.is_known or (p.methods_stack and
        all(type(step[0]).__name__ in allowed for step in p.methods_stack))
        for p in _morph().parse(word.casefold()))


def clean_pdf_text(text):
    def hyphen(match):
        left,right=match[1],match[2]
        return left+right if known(left+right) else left+'-'+right
    text=re.sub(r'([А-ЯЁа-яё]+)-\s+([а-яё]+)',hyphen,text)
    def joined_hyphen(match):
        left,right=match[1],match[2]
        return left+right if dictionary_or_known_prefix(left+right) and not known(left+'-'+right) else match[0]
    text=re.sub(r'([А-ЯЁа-яё]{2,})-([а-яё]{2,})',joined_hyphen,text)
    text=' '.join(text.split())
    words=text.split(' ');index=0
    while index+1<len(words):
        left=re.fullmatch(r'(.*?)([А-ЯЁа-яё]{1,30})',words[index])
        right=re.fullmatch(r'([а-яё]{1,30})([.,;:!?»)]*)',words[index+1])
        if (left and right and known(left[2]+right[1])
                and not (known(left[2]) and known(right[1]))):
            words[index]=left[1]+left[2]+right[1]+right[2]
            words.pop(index+1)
            index=max(0,index-1)
        else:index+=1
    text=' '.join(words)
    def bullet(match):
        previous=text[:match.start()].rstrip()
        return match[0] if previous and (previous[-1].isdigit() or previous[-1]==')') else ''
    text=re.sub(r'(?<!\w)%\s+(?=[а-яa-z]\))',bullet,text)
    text=re.sub(r'^%\s+(?=[А-ЯЁA-Z])','',text)
    text=re.sub(r'(?<!\w)%\s+(?=(?:можно|нельзя|допускается|разрешается)\b)',bullet,text,flags=re.I)
    return text


def answer_text(text,question):
    text=clean_pdf_text(text)
    if terms(question) & {'статья','пункт','подпункт','часть','номер','ссылка'}:
        return text
    depth=0;start=None;ranges=[]
    for index,char in enumerate(text):
        if char=='(':
            if depth==0:start=index
            depth+=1
        elif char==')' and depth:
            depth-=1
            if depth:continue
            inner=text[start+1:index]
            if not re.match(r'^(?:например\b|пункт[а-я]*\b|пп?\.|стать[яи]\b|ст\.|част[ьи]\b|ч\.)',inner,re.I):
                continue
            if re.search(r'\b(?:если|кроме|исключени[а-я]*|при условии|котор[а-я]+)\b',inner,re.I):
                continue
            prose=re.sub(r'«[^»]*»|"[^"]*"','',inner)
            if any(_morph().parse(word)[0].tag.POS in {'VERB','INFN','GRND','PRTS'}
                   for word in re.findall(r'[А-ЯЁа-яё]+',prose)):
                continue
            ranges.append((start,index+1))
    for left,right in reversed(ranges):text=text[:left]+text[right:]
    return re.sub(r' +([,.;:!?])',r'\1',' '.join(text.split()))
