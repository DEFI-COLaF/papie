"""Original code from pie.utils"""

import unicodedata


def lower_str(s):
    return s.lower()


def apply_utfnorm(s, form='NFKD'):
    return unicodedata.normalize(form, s)


def drop_diacritics(s):
    return ''.join(c for c in unicodedata.normalize('NFD', s)
                   if unicodedata.category(c) != 'Mn')

