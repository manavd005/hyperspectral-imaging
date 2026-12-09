import React from "react";

export const PageHeroSkeleton: React.FC = () => (
  <section className="surface-card p-7 lg:p-8 space-y-6">
    <div className="space-y-3">
      <div className="h-7 w-56 rounded-full skeleton-shimmer" />
      <div className="h-10 w-3/4 rounded-xl skeleton-shimmer" />
      <div className="h-5 w-2/3 rounded-lg skeleton-shimmer" />
    </div>
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      {[0, 1, 2, 3].map((k) => (
        <div key={k} className="h-28 rounded-xl border border-stone-200 p-5 space-y-2.5 bg-[#fafaf8]">
          <div className="h-4 w-24 rounded skeleton-shimmer" />
          <div className="h-8 w-28 rounded-lg skeleton-shimmer" />
          <div className="h-3.5 w-36 rounded skeleton-shimmer" />
        </div>
      ))}
    </div>
  </section>
);

export const TwoColVisualSkeleton: React.FC = () => (
  <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
    {[0, 1].map((k) => (
      <div key={k} className="surface-card p-6 lg:p-7 space-y-4">
        <div className="h-6 w-56 rounded-lg skeleton-shimmer" />
        <div className="h-4 w-full rounded skeleton-shimmer" />
        <div className="aspect-square w-full rounded-xl skeleton-shimmer" />
      </div>
    ))}
  </section>
);

export const SamplePageSkeleton: React.FC = () => (
  <div className="space-y-8" aria-busy="true" aria-label="Loading sample cube">
    <PageHeroSkeleton />
    <TwoColVisualSkeleton />
  </div>
);

export const IndicesPageSkeleton: React.FC = () => (
  <div className="space-y-8" aria-busy="true" aria-label="Computing vegetation indices">
    <section className="surface-card p-7 lg:p-8 space-y-4">
      <div className="h-9 w-80 rounded-xl skeleton-shimmer" />
      <div className="h-5 w-1/2 rounded-lg skeleton-shimmer" />
      <div className="h-12 w-full rounded-xl skeleton-shimmer" />
    </section>
    <TwoColVisualSkeleton />
  </div>
);

export const MLPageSkeleton: React.FC = () => (
  <div className="space-y-8" aria-busy="true" aria-label="Loading machine learning models">
    <PageHeroSkeleton />
    <section className="surface-card p-7 lg:p-8 space-y-6">
      <div className="h-8 w-72 rounded-xl skeleton-shimmer" />
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-7 h-64 rounded-xl skeleton-shimmer" />
        <div className="xl:col-span-5 h-64 rounded-xl skeleton-shimmer" />
      </div>
    </section>
  </div>
);
