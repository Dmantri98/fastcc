#include "taco.h"
using namespace taco;
Tensor<double> getCSFOrder(Tensor<double> inp,
                           std::vector<IndexVar> currentOrder,
                           std::vector<IndexVar> newOrder) {
  // call a transpose such that the currentOrder is transformed to newOrder
  std::vector<int> transposeVec;
  for (auto &i : newOrder) {
    auto position = std::find(currentOrder.begin(), currentOrder.end(), i);
    transposeVec.push_back(position - currentOrder.begin());
  }
  return inp.transpose(transposeVec);
}
void fused(Tensor<double> g0_disk, Tensor<double> c0_disk,
           Tensor<double> c1_disk, Tensor<double> Ires_disk,
           Tensor<double> g1_disk) {
  IndexVar a1("a1");
  IndexVar a2("a2");
  IndexVar i1("i1");
  IndexVar k1("k1");
  IndexVar m2("m2");
  IndexVar m1("m1");
  IndexVar i2("i2");
  Tensor<double> g0 = getCSFOrder(g0_disk, {m1, m2, k1}, {k1, m1, m2});
  Tensor<double> c0 = getCSFOrder(c0_disk, {i1, m1, a1}, {a1, i1, m1});
  Tensor<double> c1 = getCSFOrder(c1_disk, {i2, m2, a2}, {i2, a2, m2});
  Tensor<double> Ires = Ires_disk;
  Tensor<double> g1 = g1_disk;
  TensorVar g0_var = g0.getTensorVar();
  TensorVar c0_var = c0.getTensorVar();
  TensorVar c1_var = c1.getTensorVar();
  TensorVar Ires_var = Ires.getTensorVar();
  TensorVar g1_var = g1.getTensorVar();
  TensorVar g0c0 =
      TensorVar("g0c0", Type(Float64, {1, 1}), {taco::dense, taco::dense});
  TensorVar g0c0c1 = TensorVar("g0c0c1", Type(Float64, {1}), {taco::dense});
  auto fused_ir = forall(
      a1,
      forall(
          i1,
          where(
              forall(i2,
                     forall(a2,
                            where(forall(k1, Ires_var(a1, i1, i2, a2) +=
                                             g1_var(i1, i2, k1) * g0c0c1(k1)),
                                  forall(m2, forall(k1, g0c0c1(k1) +=
                                                        g0c0(m2, k1) *
                                                        c1_var(i2, a2, m2)))))),
              forall(k1, forall(m1, forall(m2, g0c0(k1, m2) +=
                                               g0_var(k1, m1, m2) *
                                               c0_var(a1, i1, m1)))))));
  ;
  Ires(a1, i1, i2, a2) +=
      g0(k1, m1, m2) * c0(a1, i1, m1) * c1(i2, a2, m2) * g1(i1, i2, k1);
  Ires.compile(fused_ir);
  auto start = std::chrono::high_resolution_clock::now();
  Ires.assemble();
  Ires.compute();
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> elapsed = end - start;
  std::cout << "Time fused:  " << elapsed.count() << " ms " << std::endl;
}

void unfused(Tensor<double> g0_disk, Tensor<double> c0_disk,
             Tensor<double> c1_disk, Tensor<double> Ires_disk,
             Tensor<double> g1_disk) {
  // I0(i1, a1, k1, u2) = g0(k1, u2, u1) * c(i1, a1, u1)
  // I1(i2, a2, i1, a1, k1) = I0(i1, a1, k1, u2) * c(i2, a2, u2)
  // R(i2, a2, i1, a1) = g1(i2, i1, k1) * I1(i2, a2, i1, a1, k1)

  auto i = g1_disk.getDimension(0);
  auto mu = g0_disk.getDimension(0);
  auto k = g0_disk.getDimension(2);
  auto a = c0_disk.getDimension(2);

  IndexVar a1("a1");
  IndexVar a2("a2");
  IndexVar i1("i1");
  IndexVar k1("k1");
  IndexVar m2("m2");
  IndexVar m1("m1");
  IndexVar i2("i2");
  Tensor<double> g0 = getCSFOrder(g0_disk, {m1, m2, k1}, {k1, m2, m1});
  Tensor<double> c0 = getCSFOrder(c0_disk, {i1, m1, a1}, {i1, a1, m1});
  Tensor<double> c1 = getCSFOrder(c1_disk, {i2, m2, a2}, {i2, a2, m2});
  Tensor<double> Ires = Ires_disk;
  Tensor<double> g1 = g1_disk;
  Tensor<double> I0 = Tensor<double>("I0", {i, a, k, mu},
                       {taco::dense, taco::sparse, taco::sparse, taco::sparse});
  Tensor<double> I1 = Tensor<double>("I1", {i, a, i, a, k},
                       {taco::dense, taco::sparse, taco::sparse, taco::sparse,
                        taco::sparse});
  
  I0(i1, a1, k1, m2) += g0(k1, m2, m1) * c0(i1, a1, m1);
  I1(i2, a2, i1, a1, k1) += I0(i1, a1, k1, m2) * c1(i2, a2, m2);
  Ires(i2, a2, i1, a1) += g1(i2, i1, k1) * I1(i2, a2, i1, a1, k1);
  I0.compile();
  I1.compile();
  Ires.compile();
  auto start = std::chrono::high_resolution_clock::now();
  I0.assemble();
  I0.compute();
  I1.assemble();
  I1.compute();
  Ires.assemble();
  Ires.compute();
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> elapsed = end - start;
  std::cout << "Time unfused:  " << elapsed.count() << " ms " << std::endl;
}
        


