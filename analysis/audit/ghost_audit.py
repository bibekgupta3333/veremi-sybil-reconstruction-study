class GenuinePseudonyms:
    @staticmethod
    def pattern(p: int, v: int) -> tuple[bool, int]:
        """(p follows the vehicle's pseudonym pattern, its index k)."""
        m = 10 ** (len(str(v)) + 2)
        return p >= m and (p % m) // 10 == v, p // m

    @classmethod
    def is_genuine(cls, p: int, v: int) -> bool:
        ok, k = cls.pattern(p, v)
        return ok and k == 1
