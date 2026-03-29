from mrjob.job import MRJob
from mrjob.step import MRStep
import math
from collections import defaultdict
class Proj1(MRJob):
    def configure_args(self):
        super(Proj1, self).configure_args()
        self.add_passthru_arg('--k', type=int, default=2, help='Number of top terms to return')
    def steps(self):
        return [
            MRStep(
                mapper=self.mapper_get_terms,
                combiner=self.combiner_count_terms,
                reducer=self.reducer_count_terms
            ),
            MRStep(
                reducer=self.reducer_find_top_k
            ),
            MRStep(
                reducer=self.reducer_sort_final_output
            )
        ]
    def mapper_get_terms(self, _, line):
        date, text = line.split(',', 1)
        year = date[:4]
        terms = text.split()
        for term in terms:
            yield (year, term), 1
        yield (year, "*"), 1
    def combiner_count_terms(self, key, counts):
        yield key, sum(counts)
    def reducer_count_terms(self, key, counts):
        year, term = key
        term_count = sum(counts)
        yield year, (term, term_count)
    def reducer_find_top_k(self, year, term_counts):
        term_dict = defaultdict(int)
        total_headlines = 0
        for term, count in term_counts:
            if term == "*":
                total_headlines = count
            else:
                term_dict[term] += count
        term_weights = []
        for term, tf in term_dict.items():
            idf = math.log10(total_headlines / tf)
            weight = tf * idf
            term_weights.append((weight, term))
        top_k_terms = sorted(term_weights, key=lambda x: (-x[0], x[1]))
        for weight, term in top_k_terms[:self.options.k]:
            yield None, (year, f"{term},{weight}")
    def reducer_sort_final_output(self, _, year_term_weight_pairs):
        sorted_output = sorted(year_term_weight_pairs, key=lambda x: x[0])
        for year, term_weight in sorted_output:
            yield year, term_weight
if __name__ == '__main__':
    Proj1.run()
