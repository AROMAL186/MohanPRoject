import { useState, useEffect } from 'react';
import axios from 'axios';
import { KPICard } from '@/components/dashboard/KPICard';
import { Drug, DrugCard } from '@/components/dashboard/DrugCard';
import { SafetyAnalysisCard } from '@/components/dashboard/SafetyAnalysisCard';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Button } from '@/components/ui/button';
import { DollarSign, Pill, BarChart2, MapPin, AlertCircle, Info, TrendingDown } from 'lucide-react';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Skeleton } from '@/components/ui/skeleton';

interface RecommendationResponse {
  original_drugs: Drug[];
  recommended_drugs?: Drug[];
  analysis?: any;
  error?: string;
}

const API_BASE_URL = 'http://localhost:5000/api';

export default function Dashboard() {
  const [stats, setStats] = useState<any>(null);
  const [allDrugs, setAllDrugs] = useState<Drug[]>([]);
  const [selectedDrugs, setSelectedDrugs] = useState<string[]>([]);
  const [recommendation, setRecommendation] = useState<RecommendationResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [statsRes, drugsRes] = await Promise.all([
          axios.get(`${API_BASE_URL}/drug-stats`),
          axios.get(`${API_BASE_URL}/drugs`),
        ]);
        setStats(statsRes.data);
        setAllDrugs(drugsRes.data.drugs);
      } catch (err) {
        setError("Could not load initial dashboard data.");
      }
    };
    fetchData();
  }, []);

  const handleGetRecommendation = async () => {
    if (selectedDrugs.length === 0) {
        setError("Please select at least one drug.");
        return;
    };
    setIsLoading(true);
    setError(null);
    setRecommendation(null);
    try {
      const response = await axios.post(`${API_BASE_URL}/recommend`, { drug_names: selectedDrugs });
      setRecommendation(response.data);
    } catch (err: any) {
      setError(err.response?.data?.error || "An unknown network error occurred.");
    } finally {
      setIsLoading(false);
    }
  };

  const renderRecommendationResult = () => {
    if (isLoading) return <Skeleton className="h-72 w-full mt-6" />;
    if (!recommendation) return null;

    // This is the correct logic for showing the alert for 'KETODERM'
    if (recommendation.error) {
      return (
        <Alert variant="destructive" className="mt-6 animate-in fade-in">
          <Info className="h-4 w-4" />
          <AlertTitle>Model Response</AlertTitle>
          <AlertDescription>{recommendation.error}</AlertDescription>
        </Alert>
      );
    }
    
    if (recommendation.analysis?.type === 'single_drug' && recommendation.recommended_drugs) {
      const original = recommendation.original_drugs[0];
      const recommended = recommendation.recommended_drugs[0];
      const { analysis } = recommendation;
      
      return (
        <Card className="mt-6 animate-in fade-in">
          <CardHeader>
            <CardTitle>Single Drug Recommendation Result</CardTitle>
          </CardHeader>
          <CardContent className="grid md:grid-cols-2 gap-6">
            <div>
              <h3 className="font-semibold mb-2 text-sm text-muted-foreground">Original Drug</h3>
              <DrugCard drug={original} />
              <h3 className="font-semibold mb-2 mt-4 text-sm text-muted-foreground">Recommended Alternative</h3>
              <DrugCard drug={recommended} className="border-2 border-primary" />
            </div>
            <Card>
              <CardHeader><CardTitle className="text-lg">Impact Analysis</CardTitle></CardHeader>
              <CardContent className="space-y-4 text-center">
                <div>
                  <p className="text-sm text-muted-foreground">Potential Saving Per Member</p>
                  <p className="text-3xl font-bold text-success">${analysis.cost_saving_per_member.toFixed(2)}</p>
                </div>
                <div className="flex items-center justify-center p-3 bg-muted/50 rounded-lg">
                   <TrendingDown className="h-6 w-6 mr-2 text-success" />
                   <span className="text-xl font-bold text-success">
                     {analysis.percentage_saving.toFixed(1)}% Cost Reduction
                   </span>
                </div>
              </CardContent>
            </Card>
          </CardContent>
        </Card>
      );
    }
    
    if (recommendation.analysis?.type === 'combination' && recommendation.recommended_drugs) {
      const [orig1, orig2] = recommendation.original_drugs;
      const [rec1, rec2] = recommendation.recommended_drugs;
      const { analysis } = recommendation;

      return (
        <Card className="mt-6 animate-in fade-in">
          <CardHeader><CardTitle>Drug Combination Recommendation Result</CardTitle></CardHeader>
          <CardContent className="space-y-6">
            <div className="grid md:grid-cols-2 gap-6">
              <div>
                <h3 className="font-semibold mb-2 text-center">Original Pair (Total: ${(orig1.pmpm_cost + orig2.pmpm_cost).toFixed(2)})</h3>
                <div className="space-y-4"><DrugCard drug={orig1} /><DrugCard drug={orig2} /></div>
              </div>
              <div className='border-2 border-primary rounded-lg p-4'>
                <h3 className="font-semibold mb-2 text-center text-primary">Recommended Pair (Total: ${(rec1.pmpm_cost + rec2.pmpm_cost).toFixed(2)})</h3>
                <div className="space-y-4"><DrugCard drug={rec1} /><DrugCard drug={rec2} /></div>
              </div>
            </div>
            <div className="grid md:grid-cols-2 gap-6">
              <Card>
                <CardHeader><CardTitle className="text-lg">Financial Impact</CardTitle></CardHeader>
                <CardContent className="space-y-4 text-center">
                   <div>
                     <p className="text-sm text-muted-foreground">Total Potential Monthly Saving</p>
                     <p className="text-3xl font-bold text-success">${analysis.total_cost_saving.toFixed(2)}</p>
                   </div>
                   <div className="flex items-center justify-center p-3 bg-muted/50 rounded-lg">
                      <TrendingDown className="h-6 w-6 mr-2 text-success" />
                      <span className="text-xl font-bold text-success">
                        {analysis.percentage_saving.toFixed(1)}% Cost Reduction
                      </span>
                   </div>
                </CardContent>
              </Card>
              <SafetyAnalysisCard
                risk={analysis.interaction_risk}
                description={analysis.interaction_description}
              />
            </div>
          </CardContent>
        </Card>
      );
    }
    return null;
  };

  return (
    <div className="space-y-6 p-4 md:p-6">
      <h1 className="text-3xl font-bold tracking-tight">PBM Analytics Dashboard</h1>
      {error && !stats ? (
        <Alert variant="destructive"><AlertCircle className="h-4 w-4" /><AlertTitle>Initialization Error</AlertTitle><AlertDescription>{error}</AlertDescription></Alert>
      ) : (
        <div className="grid gap-4 md:grid-cols-4">
          <KPICard title="Total Unique Drugs" value={stats?.total_drugs || 0} icon={<Pill className="h-4 w-4" />} />
          <KPICard title="Avg. PMPM Cost" value={stats?.avg_pmpm || 0} format="currency" icon={<DollarSign className="h-4 w-4" />} />
          <KPICard title="Therapeutic Classes" value={stats?.therapeutic_classes || 0} icon={<BarChart2 className="h-4 w-4" />} />
          <KPICard title="States Covered" value={stats?.states_covered || 0} icon={<MapPin className="h-4 w-4" />} />
        </div>
      )}
      <Card>
        <CardHeader>
          <CardTitle>Drug Alternative Recommender</CardTitle>
          <CardDescription>Select one or two drugs to find cost-effective, safe alternatives.</CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col md:flex-row gap-4 items-center">
          <div className="grid gap-2 w-full">
            <Select onValueChange={(v) => setSelectedDrugs(curr => [v, curr?.[1]].filter(Boolean) as string[])}>
              <SelectTrigger><SelectValue placeholder="Choose Drug 1..." /></SelectTrigger>
              <SelectContent>{allDrugs.map(d => <SelectItem key={d.drug_name + '1'} value={d.drug_name}>{d.drug_name}</SelectItem>)}</SelectContent>
            </Select>
          </div>
          <div className="grid gap-2 w-full">
            <Select onValueChange={(v) => setSelectedDrugs(curr => [curr?.[0], v].filter(Boolean) as string[])}>
              <SelectTrigger><SelectValue placeholder="Choose Drug 2 (Optional)..." /></SelectTrigger>
              <SelectContent>{allDrugs.map(d => <SelectItem key={d.drug_name + '2'} value={d.drug_name}>{d.drug_name}</SelectItem>)}</SelectContent>
            </Select>
          </div>
          <Button onClick={handleGetRecommendation} disabled={isLoading || !allDrugs.length} className="mt-4 md:mt-0 w-full md:w-auto">
            {isLoading ? "Analyzing..." : "Get Recommendation"}
          </Button>
        </CardContent>
      </Card>
      {error && stats && <Alert variant="destructive" className="mt-6"><AlertCircle className="h-4 w-4" /><AlertTitle>Error</AlertTitle><AlertDescription>{error}</AlertDescription></Alert>}
      {renderRecommendationResult()}
    </div>
  );
}