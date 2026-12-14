"""MBPP+ tasks rewritten by hand because the automated pipeline did not produce a valid rewrite."""
from __future__ import annotations

from .prompts import Rewrite

MANUAL_REWRITES: dict[str, Rewrite] = {
    '271': Rewrite(
        code='''\
def even_Power_Sum(n):
    return sum(x ** 3 for x in range(2, 2 * n + 1, 2))''',
        prompt='''\
Write a python function that takes in an integer n and finds the sum of the first n even natural numbers that are raised to the third power.
assert even_Power_Sum(2) == 72''',
        old_entry_point='even_Power_Sum',
        new_entry_point='even_Power_Sum',
    ),
    '596': Rewrite(
        code='''\
import sys

def tuple_size(tuple_list):
    return sys.getsizeof(tuple_list) * 8''',
        prompt='''\
Write a function to find the size in bits of the given tuple.
assert tuple_size(('A', 1, 'B', 2, 'C', 3)) == sys.getsizeof(('A', 1, 'B', 2, 'C', 3)) * 8''',
        old_entry_point='tuple_size',
        new_entry_point='tuple_size',
    ),
    '100': Rewrite(
        code='''\
def next_largest_palindrome(num):
    if all(digit == '0' for digit in str(num)):
        # Special case: if all digits are 0, next palindrome is 1
        return 1
    else:
        num_list = [int(digit) for digit in str(num)]
        n = len(num_list)
        mid = n // 2
        left_larger = False
        i = mid - 1
        j = mid + 1 if n % 2 else mid
        while i >= 0 and num_list[i] == num_list[j]:
            i -= 1
            j += 1
        if i < 0 or num_list[i] > num_list[j]:
            left_larger = True
        while i >= 0:
            num_list[j] = num_list[i]
            j += 1
            i -= 1
        if left_larger:
            carry = 1
            i = mid - 1
            if n % 2:
                num_list[mid] += carry
                carry = num_list[mid] // 10
                num_list[mid] %= 10
                j = mid + 1
            else:
                j = mid
            while i >= 0:
                num_list[i] += carry
                carry = num_list[i] // 10
                num_list[i] %= 10
                num_list[j] = num_list[i]
                j += 1
                i -= 1
        return int("".join(map(str, num_list)))''',
        prompt='''\
Write a function to find the next largest palindrome of a specified integer (could be equal to the given integer), returned as an integer.
assert next_largest_palindrome(101)==111''',
        old_entry_point='next_smallest_palindrome',
        new_entry_point='next_largest_palindrome',
    ),
    '255': Rewrite(
        code='''\
from itertools import permutations
def permutations_colors(l, n):
    return list(permutations(l, n))''',
        prompt='''\
Write a function that takes in a list and length n, and generates all permutations (without repetition) of the elements of the list and returns a list with a tuple for each permutation.
assert permutations_colors( ["Red","Green","Blue"],1)==[('Red',), ('Green',), ('Blue',)]''',
        old_entry_point='combinations_colors',
        new_entry_point='permutations_colors',
    ),
    '737': Rewrite(
        code='''\
import re 
def check_str_cap(string): 
    if not isinstance(string, str):
        return False
    regex = r'^[AEIOU][A-Za-z0-9_]*'
    return bool(re.search(regex, string))''',
        prompt='''\
Write a function to check whether the given string is starting with an uppercase vowel or not using regex. The function should return False if the input is not a string.
assert check_str_cap("Annie")
assert not check_str_cap(None)''',
        old_entry_point='check_str',
        new_entry_point='check_str_cap',
    ),
}
