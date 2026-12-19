"""Harder synthetic coding tasks for model trials; trusted tests run only in a sandbox."""
from __future__ import annotations

TASKS = (
    ('merge_intervals', 'Implement merge_intervals(intervals). Input is a list of two-integer lists [start,end]. Return a new list of lists sorted by start, merging overlapping or touching intervals. Raise ValueError when start exceeds end. Do not mutate the input. Empty input returns [].'),
    ('topological_order', 'Implement topological_order(dependencies). Input maps string node names to lists of prerequisite names. Include nodes mentioned only as prerequisites. Return a topological list, choosing the lexicographically smallest available node at every step. Raise ValueError for a cycle. Do not mutate the input.'),
    ('LRUCache', 'Implement class LRUCache(capacity). capacity must be a positive int (reject bool, zero, negative, non-int with ValueError). Methods: get(key) returns the value or -1 when absent and marks the key most recently used; put(key, value) inserts or updates and marks it most recently used, evicting the least recently used key when over capacity; __len__ returns the number of stored keys. get and put must be O(1) average.'),
    ('eval_expr', 'Implement eval_expr(text) that evaluates an integer arithmetic expression with +, -, *, // (floor division like Python), parentheses, unary minus and arbitrary whitespace. Operator precedence and left associativity follow Python. Return an int. Raise ValueError for malformed input, empty input, unknown characters or division by zero. Do not use eval, exec, compile or the ast module.'),
    ('wildcard_match', 'Implement wildcard_match(pattern, text) returning True when the whole text matches pattern, where ? matches exactly one character and * matches any sequence including empty. All other characters match literally. It must run in O(len(pattern)*len(text)) time or better, including for patterns with many stars.'),
    ('compare_versions', 'Implement compare_versions(a, b) for semantic versions MAJOR.MINOR.PATCH with an optional -PRERELEASE of dot-separated identifiers (build metadata after + is ignored). Return -1, 0 or 1. Follow SemVer 2.0.0 precedence: a prerelease is lower than its release; numeric identifiers compare numerically and are lower than alphanumeric ones; alphanumeric compare in ASCII order; a shorter identifier list is lower when all preceding are equal. Raise ValueError for invalid versions, including leading zeros in numeric parts.'),
    ('compress_ranges', 'Implement compress_ranges(numbers) that takes an iterable of ints (possibly unsorted, with duplicates) and returns a string of comma-separated ranges in ascending order, where runs of three or more consecutive integers become "a-b", and other numbers are listed individually; negative numbers are allowed (e.g. "-3--1"). Empty input returns "". Reject bools and non-ints with TypeError.'),
    ('word_wrap', 'Implement word_wrap(text, width) that splits text on whitespace into words and greedily packs them into lines joined by single spaces, each line at most width characters, returning a list of lines. A word longer than width is split into chunks of exactly width characters (the last chunk may be shorter), each starting a new line; following words may continue on the line holding the final chunk. width must be a positive int (reject bool and non-int), otherwise ValueError. Empty or whitespace-only text returns [].'),
)


def prompt(index: int) -> tuple[str, str]:
    name, task = TASKS[index % len(TASKS)]
    return name, ('You are implementing a utility for a Python application. Return ONLY one complete Python module, with '
                  'standard-library imports if needed, no Markdown fences, no test code and no top-level execution.\nTask:\n'
                  + task + '\nThe public name must be exactly the requested one.')


RUNNER = r'''
import contextlib, copy, io, json, sys, time
payload=json.load(sys.stdin)
name=payload['name'];code=payload['code'].strip()
if code.startswith('```'):
    lines=code.splitlines();code='\n'.join(lines[1:-1]) if lines[-1].strip()=='```' else '\n'.join(lines[1:])
ns={'__name__':'candidate'}
passed=0;failed=[]
def run(label,fn,expected=None,error=None):
    global passed
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            value=fn()
        ok=error is None and value==expected
    except BaseException as exc:
        ok=error is not None and isinstance(exc,error)
    if ok:passed+=1
    else:failed.append(label)
def call(label,args,expected=None,error=None):
    f=ns[name];original=copy.deepcopy(args)
    def fn():
        try:return f(*args)
        finally:
            if args!=original:raise AssertionError('mutated')
    run(label,fn,expected,error)
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(code,'candidate.py','exec'),ns)
    if name=='merge_intervals':
        call('empty',([],),[]);call('overlap',([[5,8],[1,3],[2,6]],),[[1,8]]);call('touch',([[4,5],[1,4]],),[[1,5]])
        call('nested',([[1,10],[2,3],[12,14]],),[[1,10],[12,14]]);call('negative',([[-4,-2],[-3,0],[7,7]],),[[-4,0],[7,7]])
        call('invalid',([[4,2]],),error=ValueError)
    elif name=='topological_order':
        call('empty',({},),[]);call('order',({'c':['a','b'],'b':['a'],'a':[]},),['a','b','c'])
        call('referenced',({'z':['x'],'a':[]},),['a','x','z']);call('tie',({'z':[],'a':[],'b':[]},),['a','b','z'])
        call('new_ready',({'a':[],'b':['a'],'z':[]},),['a','b','z']);call('cycle',({'a':['b'],'b':['a']},),error=ValueError)
        call('self_cycle',({'a':['a']},),error=ValueError)
    elif name=='LRUCache':
        C=ns['LRUCache']
        def basic():
            c=C(2);c.put(1,1);c.put(2,2);a=c.get(1);c.put(3,3);b=c.get(2);c.put(4,4)
            return (a,b,c.get(1),c.get(3),c.get(4),len(c))
        run('basic',basic,(1,-1,-1,3,4,2))
        def update():
            c=C(2);c.put('a',1);c.put('b',2);c.put('a',10);c.put('c',3);return (c.get('a'),c.get('b'),c.get('c'),len(c))
        run('update_refreshes',update,(10,-1,3,2))
        def one():
            c=C(1);c.put(1,1);c.put(2,2);return (c.get(1),c.get(2))
        run('capacity_one',one,(-1,2))
        for bad in (0,-1,True,1.5):run('bad_'+str(bad),lambda bad=bad:C(bad),error=ValueError)
        def perf():
            c=C(1000);t=time.perf_counter()
            for i in range(200000):c.put(i,i);c.get(i-500)
            return time.perf_counter()-t<4
        run('perf',perf,True)
    elif name=='eval_expr':
        for label,t,v in (('add','1+2',3),('prec','2+3*4',14),('paren','(2+3)*4',20),('unary','-3+5',2),('unary_paren','-(2+3)*2',-10),
                          ('floordiv','7//2',3),('neg_floordiv','-7//2',-4),('assoc','10-4-3',3),('ws',' 2 *\t( 3 + 4 ) ',14),('double_neg','--4',4)):
            call(label,(t,),v)
        for label,t in (('empty',''),('dangling','1+'),('chars','2+a'),('unbalanced','(1+2'),('zero','1//0'),('single_slash','4/2')):
            call(label,(t,),error=ValueError)
    elif name=='wildcard_match':
        for label,a,v in (('exact',('abc','abc'),True),('q',('a?c','abc'),True),('star_empty',('a*','a'),True),('star_mid',('a*c','abbbc'),True),
                          ('no',('a*d','abc'),False),('only_star',('*',''),True),('empty_pat',('','a'),False),('q_short',('?',''),False),
                          ('multi',('*a*b*c*','xxaxxbxxcxx'),True),('literal',('a.c','abc'),False)):
            call(label,a,v)
        def perf():
            t=time.perf_counter();r=ns[name]('*a'*40+'*b','a'*3000);return (r,time.perf_counter()-t<3)
        run('perf',perf,(False,True))
    elif name=='compare_versions':
        for label,a,v in (('eq',('1.0.0','1.0.0'),0),('major',('2.0.0','1.9.9'),1),('minor',('1.2.0','1.10.0'),-1),('pre_lt_rel',('1.0.0-alpha','1.0.0'),-1),
                          ('num_vs_alpha',('1.0.0-1','1.0.0-alpha'),-1),('pre_numeric',('1.0.0-alpha.2','1.0.0-alpha.10'),-1),('shorter',('1.0.0-alpha','1.0.0-alpha.1'),-1),
                          ('ascii',('1.0.0-Beta','1.0.0-alpha'),-1),('build',('1.0.0+abc','1.0.0+xyz'),0),('rc',('1.0.0-rc.1','1.0.0-beta.11'),1)):
            call(label,a,v)
        for label,a in (('leading_zero',('01.0.0','1.0.0')),('short',('1.0','1.0.0')),('pre_leading_zero',('1.0.0-01','1.0.0')),('junk',('1.0.x','1.0.0')),('empty_pre',('1.0.0-','1.0.0'))):
            call(label,a,error=ValueError)
    elif name=='compress_ranges':
        for label,a,v in (('empty',([],),''),('basic',([1,2,3,5,7,8],),'1-3,5,7,8'),('unsorted_dups',([5,3,4,4,1],),'1,3-5'),('negative',([-3,-2,-1,1],),'-3--1,1'),
                          ('single',([7],),'7'),('long',(list(range(10)),),'0-9')):
            call(label,a,v)
        run('generator',lambda:ns[name](x for x in (3,1,2)),'1-3')
        call('bool',([1,True],),error=TypeError);call('float',([1.0],),error=TypeError)
    elif name=='word_wrap':
        for label,a,v in (('basic',('the quick brown fox',10),['the quick','brown fox']),('empty',('   ',5),[]),('exact',('aaa bbb',7),['aaa bbb']),
                          ('long_word',('abcdefghij xy',4),['abcd','efgh','ij','xy']),('long_word_join',('ab abcdefg c',3),['ab','abc','def','g c']),
                          ('ws',(' a\n\tb  c ',3),['a b','c'])):
            call(label,a,v)
        for bad in (0,-2,True,2.0):call('bad_'+str(bad),('a b',bad),error=ValueError)
    result={'passed':not failed,'cases_passed':passed,'failed_cases':failed}
except BaseException as exc:
    result={'passed':False,'error_class':type(exc).__name__}
print('WORKHORSE_RESULT:'+json.dumps(result))
'''
