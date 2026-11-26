"""Bounded literal vetoes for rule wording, not a semantic truth classifier."""
from decimal import Decimal
import re
from document_navigation import _morph,_lemma
from evidence_safety import quantities,CONDITIONAL,EXCLUSIVE
from pdf_readability import clean_pdf_text

NUMBERS=dict(ноль=0,один=1,два=2,три=3,четыре=4,пять=5,шесть=6,семь=7,восемь=8,
    девять=9,десять=10,одиннадцать=11,двенадцать=12,тринадцать=13,четырнадцать=14,
    пятнадцать=15,шестнадцать=16,семнадцать=17,восемнадцать=18,девятнадцать=19,двадцать=20,
    тридцать=30,сорок=40,пятьдесят=50,шестьдесят=60,семьдесят=70,восемьдесят=80,девяносто=90,сто=100)
AMOUNT=re.compile(r'(?P<number>\d+(?:[.,]\d+)?|[а-яё]+(?:\s+[а-яё]+){0,2})\s+'
    r'(?:(?:последовательн[а-яё]*|календарн[а-яё]*|рабоч[а-яё]*)\s+)?'
    r'(?P<unit>квартал[а-яё]*|месяц[а-яё]*|год[а-яё]*|лет|г\.|недел[а-яё]*|'
    r'день|дня|дней|час[а-яё]*|минут[а-яё]*|процент[а-яё]*)(?=\W|$)',re.I)
ABSOLUTES=(r'(?<!не )\b(?:только|лишь|исключительно|единственн[а-яё]*)\b',
           r'\bнезависимо от\b',r'\b(?:всегда|безусловно|во всех случаях|в остальных случаях)\b')
COORDINATED=re.compile(r'(\d+(?:[.,]\d+)?(?:\s*(?:,|и|или)\s*\d+(?:[.,]\d+)?)+)\s*'
    r'(%|квартал[а-яё]*|месяц[а-яё]*|год[а-яё]*|недел[а-яё]*|день|дня|дней|час[а-яё]*|процент[а-яё]*)',re.I)

def _plain_amounts(text):
    result={(unit,value) for unit,values in quantities(text).items() for value in values}
    for match in AMOUNT.finditer(text):
        number=match['number']
        if re.fullmatch(r'\d+(?:[.,]\d+)?',number):value=Decimal(number.replace(',','.'))
        else:
            tail=[]
            for word in reversed(number.split()):
                if word.casefold().startswith(('последовательн','календарн','рабоч')):continue
                values=[NUMBERS[p.normal_form] for p in _morph().parse(word) if p.normal_form in NUMBERS]
                if not values:break
                tail.append(values[0])
            if not tail:continue
            value=Decimal(sum(tail))
        word=match['unit'].casefold()
        unit=('quarter' if word.startswith('квартал') else 'month' if word.startswith('месяц') else
              'year' if word.startswith('год') or word in {'лет','г.'} else 'week' if word.startswith('недел') else
              'day' if word in {'день','дня','дней'} else 'hour' if word.startswith('час') else
              'minute' if word.startswith('минут') else 'percent')
        result.add((unit,value))
    return result

def explicit_amounts(text):
    result=_plain_amounts(text)
    # Parse each value once. A decimal comma must never recursively re-enter
    # the coordination parser as if it were a list separator.
    for match in COORDINATED.finditer(text):
        for number in re.findall(r'\d+(?:[.,]\d+)?',match[1]):
            result.update(_plain_amounts(number+' '+match[2]))
    return result

def unsupported_wording(text,proof):
    """No invented quantities/conversions or newly absolute paraphrase scope.

    This is for source paraphrasing, not calculations or repeating hypothetical
    user numbers. Synonymous semantic changes still require model review.
    """
    if explicit_amounts(text)-explicit_amounts(proof):return True
    return any(re.search(pattern,text,re.I) and not re.search(pattern,proof,re.I) for pattern in ABSOLUTES)

def repair_unlicensed_conditional_modifier(text,proof):
    """A narrow draft edit; the resulting statement still needs source review.

    Never edit exclusive participants or source-licensed exclusivity. Only an
    added modifier immediately before a conditional connector can be removed.
    """
    if EXCLUSIVE.search(proof) or not CONDITIONAL.search(proof):return text
    edited=re.sub(r'(?<!не )\b(?:только|лишь|исключительно)\s+'
        r'(?=(?:если|при\b|в\s+(?:(?:том|этом)\s+)?случае\b))','',text,flags=re.I)
    return edited[:1].upper()+edited[1:] if edited!=text else text

def inflected_witness(source,answer):
    """Find near-literal coverage, retaining token order, negation and operators.

    This only recognizes inflections, not synonyms or entailment. Comma-delimited
    components must all occur in order; it cannot skip intervening tokens within
    a component. Semantic support remains a separate mandatory review.
    """
    source=clean_pdf_text(source)
    source=re.sub(r'^(?:(?:\d+(?:\.\d+)*|[а-яёa-z])[.)]|[•·▪●–—-])\s+','',source,flags=re.I)
    pattern=r'\d+(?:[.,]\d+)?|[^\W\d_]+'
    actual=list(re.finditer(pattern,answer,re.UNICODE))
    tokens=[_lemma(m.group().casefold()) for m in actual]
    position=0;start=None;end=0;count=0
    for component in re.split(r'(?<!\d),(?!\d)|[;\n]+',source):
        expected=[_lemma(m.group().casefold()) for m in re.finditer(pattern,component,re.UNICODE)]
        if not expected:continue
        found=next((i for i in range(position,len(tokens)-len(expected)+1)
                    if tokens[i:i+len(expected)]==expected),None)
        if found is None:return ''
        if start is None:start=actual[found].start()
        end=actual[found+len(expected)-1].end();position=found+len(expected);count+=len(expected)
    return answer[start:end] if start is not None and count>=2 else ''

def literal_atom(text):
    """Do not invent a narrative from a short label or isolated value."""
    if not 3<=len(text.strip())<=180 or re.search(r'\s[—–-]\s',text):return False
    words=re.findall(r'[^\W\d_]+',text,re.UNICODE)
    return bool(words) and not any(_morph().parse(w)[0].tag.POS in {'VERB','INFN','PRTS','PRED'} for w in words)
