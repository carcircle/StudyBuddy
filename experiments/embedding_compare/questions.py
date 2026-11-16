# (질문, [관련 청크가 반드시 포함해야 하는 키워드들(모두 포함)]) — 키워드로 '관련 청크'를 자동 판정
QUESTIONS = [
 ("기본키와 후보키의 차이를 설명해줘", ["후보키", "기본키"]),
 ("정렬할 때 값이 NULL인 행은 맨 앞에 와, 맨 뒤에 와?", ["NULL 정렬"]),
 ("SELECT에서 내가 붙인 이름을 ORDER BY에서는 쓸 수 있는데, 그건 왜 되는 거야?", ["SELECT 절보다 나중에 수행"]),
 ("서브쿼리는 결과를 몇 개 돌려주느냐에 따라 어떤 종류로 나뉘어?", ["서브쿼리의 종류"]),
 ("두 SELECT 결과를 집합 연산자로 합치려면 어떤 조건을 맞춰야 해?", ["스키마(컬럼 수"]),
 ("LEFT JOIN은 그냥 JOIN이랑 결과가 어떻게 달라?", ["LEFT JOIN"]),
 ("DISTINCT는 언제 쓰나요?", ["DISTINCT"]),
 ("TRUNCATE랑 DELETE는 뭐가 달라?", ["TRUNCATE", "ROLLBACK이 불가"]),
 ("SAVEPOINT는 어디에 쓰는 거야?", ["SAVEPOINT", "지점"]),
 ("윈도우 함수에서 LAST_VALUE는 왜 범위를 따로 지정해야 해?", ["LAST_VALUE"]),
 ("HAVING이랑 WHERE는 뭐가 달라?", ["HAVING"]),
 ("계층형 질의에서 CONNECT BY PRIOR는 뭘 의미해?", ["CONNECT BY"]),
 ("ROLLUP이랑 CUBE는 어떻게 달라?", ["ROLLUP", "CUBE"]),
 ("NULLIF랑 COALESCE는 각각 뭐 하는 함수야?", ["NULLIF", "COALESCE"]),
]
