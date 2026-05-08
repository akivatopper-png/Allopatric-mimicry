"""
Simulation code for Topper, A., Ben-Oren, Y., & Kolodny, O. (2026). 
Allopatric coevolution: migratory predators may facilitate mimicry between 
geographically non-overlapping species. PNAS.

This script implements the computational model used in the manuscript.
It includes functions for running the simulation scenarios reported in the paper,
generating results csv files and creating single-run visualizations.

Primary code development: Yotam Ben-Oren (yotambenoren (at) gmail.com)
"""

import numpy as np
import random
import matplotlib.pyplot as plt

#The following code includes three functions ultimately used to generate
#the results that appear in the manuscript:
#1) "run_multiple_simulation_scenarios"
#which enables running multiple different scenarios sequentially
#while for each scenario two of the parameters are fixed while the third varies
#(migration rate, cost of encounter, and discrimination aptitude);
#2) "run_simulations" in which all other parameters are set;
#3) "two_habitats" used to generate graphs of single simulations.
#Exact instructions are provided before the aforementioned functions.

#1
def generate_pop(n,pat):
    colors = list(np.random.randint(1,11,n))
    if pat == False:
        patterns = list(np.ones(n))
    else:
        patterns = list(np.random.randint(1,4,n))
    pop = []
    for i in range(n):
        pop += [[colors[i],int(patterns[i])]]
    return pop

#2
def next_gen_m(l_predator_list,m_predator_list,model_list,mut, n_l_predators, n_m_predators, n_models, discrim, pat, interactions, cost_of_encounter = 1):
    #in this function, #interactions occur between randomly chosen models and predators
    for i in range(interactions):
        model = random.choice(model_list)
        predator_i = random.choice(range(len(l_predator_list+m_predator_list)))
        fail = cost_of_encounter
        try:
            predator = l_predator_list[predator_i]
            identity = "local"
        except:
            predator = m_predator_list[predator_i-len(l_predator_list)]
            identity = "migrant"
        if predator[0] == model[0]:
            fail *= (1-discrim)
        if pat == True:
            if predator[1] == model[1]:
                fail *= (1-discrim)
        if random.random() < fail:
            model_list.remove(model)
            if identity == "local":
                l_predator_list.remove(predator)
            else:
                m_predator_list.remove(predator)
        if len(model_list) == 0 or (len(m_predator_list) == 0 or len(l_predator_list)) == 0:
            print("a population went extinct")
            plt.show()
            return None
        
    next_l_predators = list(random.choices(l_predator_list, k=n_l_predators))
    next_m_predators = list(random.choices(m_predator_list, k=n_m_predators))
    next_models = list(random.choices(model_list, k=n_models))
    for i in range(len(next_models)):
        if random.random() < mut:
            next_models[i] = [np.random.randint(1,11),next_models[i][1]]
        if pat == True:
                if random.random() < mut:
                    next_models[i] = [next_models[i][0],np.random.randint(1,4)]
    for j in range(len(next_l_predators)):
        if random.random() < mut:
            next_l_predators[j] = [np.random.randint(1,11),next_l_predators[j][1]]
        if pat == True:
            if random.random() < mut:
                next_l_predators[j] = [next_l_predators[j][0],np.random.randint(1,4)]
    for k in range(len(next_m_predators)):
        if random.random() < mut:
            next_m_predators[k] = [np.random.randint(1,11),next_m_predators[k][1]]
        if pat == True:
            if random.random() < mut:
                next_m_predators[k] = [next_m_predators[k][0],np.random.randint(1,4)]
    random.shuffle(next_l_predators)
    random.shuffle(next_m_predators)
    random.shuffle(next_models)
       
    return (next_l_predators,next_m_predators,next_models)

#3
def count(pop,pat):
    if pat == True:
        patterns = 3
    else:
        patterns = 1
    counts = np.zeros([10,patterns],dtype = int)
    for ind in pop:
        counts[ind[0]-1][ind[1]-1] += 1
        
    return counts

#4
def bottoms(count,pat):
    if pat == False:
        return np.zeros([10,1], dtype = int)
    bottoms = np.zeros([10,3], dtype = int)
    bottoms[:,1] = count[:,0]
    for i in range(10):
        bottoms[i,2] = count[i,0]+count[i,1]
        
    return bottoms

#5
def two_for_csv(n_l_predators = 900, n_models = 1000, mut = 0.01, t_before_1 = 500, t_before_2 = 500,
                 t_max = 500, n_m_predators1 = 100, n_m_predators2 = 100, discrim = 0.9, pat = True, interactions = 1000, cost_of_encounter = 1):

    predator_list1 = generate_pop(n_l_predators, pat)
    model_list1 = generate_pop(n_models, pat)
    predator_list2 = generate_pop(n_l_predators, pat)
    model_list2 = generate_pop(n_models, pat)
    m_predator_list1 = generate_pop(n_m_predators1, pat)
    m_predator_list2 = generate_pop(n_m_predators2, pat)
    colors = ["blue","orange","green","red","purple","brown","pink","gray","olive","cyan"]
    if pat == True:
        patterns = [ "**","OO","///"]
    else:
        patterns = [""]
    
    for t in range(t_before_1):
        result = next_gen_m(predator_list1, m_predator_list1, model_list1, mut, n_l_predators, n_m_predators1, n_models, discrim, pat, interactions, cost_of_encounter)
        predator_list1 = result[0]
        m_predator_list1 = result[1]
        model_list1 = result[2]

    for t in range(t_before_2):
        result = next_gen_m(predator_list2, m_predator_list2, model_list2, mut, n_l_predators, n_m_predators2, n_models, discrim, pat, interactions, cost_of_encounter)
        predator_list2 = result[0]
        m_predator_list2 = result[1]
        model_list2 = result[2]
    
    m_predator_list = m_predator_list1+m_predator_list2
    random.shuffle(m_predator_list)

    for t in range(t_max):
        random.shuffle(m_predator_list)
        m_predator_list1 = m_predator_list[:n_m_predators1]
        m_predator_list2 = m_predator_list[n_m_predators1:]
        
        result1 = next_gen_m(predator_list1,m_predator_list1,model_list1,mut, n_l_predators, n_m_predators1, n_models, discrim, pat, interactions, cost_of_encounter)
        predator_list1 = result1[0]
        m_predator_list = result1[1]
        model_list1 = result1[2]
        result2 = next_gen_m(predator_list2,m_predator_list2,model_list2,mut, n_l_predators, n_m_predators2, n_models, discrim, pat, interactions, cost_of_encounter)
        predator_list2 = result2[0]
        m_predator_list += result2[1]
        model_list2 = result2[2]
   
    predator_counts1 = count(predator_list1, pat)
    model_counts1 = count(model_list1, pat)
    predator_counts2 = count(predator_list2, pat)
    model_counts2 = count(model_list2, pat)
    m_predator_counts = count(m_predator_list, pat)
    counts = [predator_counts1, model_counts1, predator_counts2, model_counts2, m_predator_counts]
    vectors = []

    for pop in counts:
        vector = []
        for color_count in pop:
            for pattern_count in color_count:
                vector += [[pattern_count]]
        vectors += [vector]    
        
    result = np.hstack((vectors))
    
    return (result)

#6
def export_to_csv(file_name = "Results", trials = 5, n_l_predators = 900, n_models = 1000, mut = 0.01, t_before_1 = 500, t_before_2 = 500,
                 t_max = 500, n_m_predators1 = 100, n_m_predators2 = 100, discrim = 0.9, pat = True, interactions = 1000, cost_of_encounter = 1):
    headers = np.array(["Trial number","Color","Pattern","Predator avoidance 1","Prey signal 1","Predator avoidance 2","Prey signal 2","Migratory predators avoidance"])
    results = []
    if pat == True:
        colors = [["blue"]]*3+[["orange"]]*3+[["green"]]*3+[["red"]]*3+[["purple"]]*3+[["brown"]]*3+[["pink"]]*3+[["gray"]]*3+[["olive"]]*3+[["cyan"]]*3
        patterns = [["stars"],["rings"],["stripes"]]*10
    else:
        colors = [["blue"],["orange"],["green"],["red"],["purple"],["brown"],["pink"],["gray"],["olive"],["cyan"]]
        patterns = [["blank"]]*10
    for i in range(trials):
        if pat == True:
            trial_vector = [[i+1]]*30
        else:
            trial_vector = [[i+1]]*10
        result = np.hstack((trial_vector,colors,patterns,two_for_csv(n_l_predators, n_models, mut, t_before_1, t_before_2, t_max, n_m_predators1, n_m_predators2, discrim, pat, interactions, cost_of_encounter)))      
        results += [result]
    arr = np.vstack([headers]+results)
    np.savetxt(str(file_name)+".csv",arr, delimiter = ",",fmt = "%s")
    
    return None
#_______________________________________

#The "two_habitats" function produces graphs of single simulation runs according to the following
#parameters: n_l_predators = number of local predators in each community; n_models = number of prey in each community;
#mut = mutation rate; t_before_1 = number of generations before community 1 experiences migratory predators;
#t_before_2 = number of generations before communuty 2 experiences migratory predators; t_max = maximum number of generation per trial;
#n_m_predators1 = number of migratory predators experienced by community 1; n_m_predators2 = number of migratory predators experienced by community 2;
#discrim = discrimination aptitude; plot_every = number of generations between each row in the plot;
#pat = inclusion of patterns in the simulation (True/False); cost_of_encounter = cost of encounter.
    
def two_habitats(n_l_predators = 900, n_models = 1000, mut = 0.01, t_before_1 = 500, t_before_2 = 500,
                 t_max = 500, n_m_predators1 = 100, n_m_predators2 = 100, discrim = 0.9, plot_every = 50, pat = True, interactions = 1000, cost_of_encounter = 1):

    predator_list1 = generate_pop(n_l_predators, pat)
    model_list1 = generate_pop(n_models, pat)
    predator_list2 = generate_pop(n_l_predators, pat)
    model_list2 = generate_pop(n_models, pat)
    m_predator_list1 = generate_pop(n_m_predators1, pat)
    m_predator_list2 = generate_pop(n_m_predators2, pat)
    colors = ["blue","orange","green","red","purple","brown","pink","gray","olive","cyan"]
    if pat == True:
        patterns = [ "**","OO","///"]
    else:
        patterns = [""]
    fig, axs = plt.subplots(round(t_max/plot_every)+1,5, sharex = True)
    fig.supylabel("Generation")
    axs[0,0].set_ylabel("0")
    axs[0,1].set_title("Prey signal 1")
    axs[0,0].set_title("Predator avoidance 1")
    axs[0,3].set_title("Prey signal 2")
    axs[0,2].set_title("Predator avoidance 2")
    axs[0,4].set_title("Migratory\n predator avoidance")
    
    for t in range(t_before_1):
        result = next_gen_m(predator_list1, m_predator_list1, model_list1, mut, n_l_predators, n_m_predators1, n_models, discrim, pat, interactions, cost_of_encounter)
        predator_list1 = result[0]
        m_predator_list1 = result[1]
        model_list1 = result[2]

    for t in range(t_before_2):
        result = next_gen_m(predator_list2, m_predator_list2, model_list2, mut, n_l_predators, n_m_predators2, n_models, discrim, pat, interactions, cost_of_encounter)
        predator_list2 = result[0]
        m_predator_list2 = result[1]
        model_list2 = result[2]

    predator_counts1 = count(predator_list1, pat)
    model_counts1 = count(model_list1, pat)
    predator_bottoms1 = bottoms(predator_counts1, pat)
    model_bottoms1 = bottoms(model_counts1, pat)
    axs[0,0].set_yticks([])
    axs[0,1].set_yticks([])
    
    for i in range(len(patterns)):
        axs[0,0].bar(colors, predator_counts1[:,i], color = colors, hatch = patterns[i],bottom = predator_bottoms1[:,i],edgecolor='black')
        axs[0,1].bar(colors, model_counts1[:,i], color = colors,  hatch = patterns[i],bottom = model_bottoms1[:,i],edgecolor='black')
        axs[0,1].set_yticks([])

    predator_counts2 = count(predator_list2, pat)
    model_counts2 = count(model_list2, pat)
    predator_bottoms2 = bottoms(predator_counts2, pat)
    model_bottoms2 = bottoms(model_counts2, pat)
    axs[0,2].set_yticks([])
    axs[0,3].set_yticks([])
    
    for i in range(len(patterns)):
        axs[0,2].bar(colors, predator_counts2[:,i], label = colors, color = colors, hatch = patterns[i],bottom = predator_bottoms2[:,i],edgecolor='black')
        axs[0,3].bar(colors, model_counts2[:,i], label = colors, color = colors,  hatch = patterns[i],bottom = model_bottoms2[:,i],edgecolor='black')

    axs[0,4].set_yticks([])
    m_predator_list = m_predator_list1+m_predator_list2
    random.shuffle(m_predator_list)
    m_predator_counts = count(m_predator_list, pat)
    m_predator_bottoms = bottoms(m_predator_counts, pat)

    for i in range(len(patterns)):
        axs[0,4].bar(colors, m_predator_counts[:,i], label = colors, color = colors, hatch = patterns[i],bottom = m_predator_bottoms[:,i],edgecolor='black')
   
    for t in range(t_max):
        random.shuffle(m_predator_list)
        m_predator_list1 = m_predator_list[:n_m_predators1]
        m_predator_list2 = m_predator_list[n_m_predators1:]
        
        result1 = next_gen_m(predator_list1,m_predator_list1,model_list1,mut, n_l_predators, n_m_predators1, n_models, discrim, pat, interactions, cost_of_encounter)
        predator_list1 = result1[0]
        m_predator_list = result1[1]
        model_list1 = result1[2]
        result2 = next_gen_m(predator_list2,m_predator_list2,model_list2,mut, n_l_predators, n_m_predators2, n_models, discrim, pat, interactions, cost_of_encounter)
        predator_list2 = result2[0]
        m_predator_list += result2[1]
        model_list2 = result2[2]

        
        if (t+1)%plot_every == 0:
            predator_counts1 = count(predator_list1, pat)
            model_counts1 = count(model_list1, pat)
            predator_bottoms1 = bottoms(predator_counts1, pat)
            model_bottoms1 = bottoms(model_counts1, pat)
            axs[int(t/plot_every)+1,0].set_ylabel(str(t+1))
            axs[int(t/plot_every)+1,0].set_yticks([])
            axs[int(t/plot_every)+1,0].set_xticks([])
            axs[int(t/plot_every)+1,1].set_yticks([])
            for i in range(len(patterns)):
                axs[int(t/plot_every)+1,0].bar(colors, predator_counts1[:,i], label = colors, color = colors, hatch = patterns[i],bottom = predator_bottoms1[:,i],edgecolor='black')
                axs[int(t/plot_every)+1,1].bar(colors, model_counts1[:,i], color = colors,  hatch = patterns[i],bottom = model_bottoms1[:,i],edgecolor='black')

            predator_counts2 = count(predator_list2, pat)
            model_counts2 = count(model_list2, pat)
            predator_bottoms2 = bottoms(predator_counts2, pat)
            model_bottoms2 = bottoms(model_counts2, pat)
            axs[int(t/plot_every)+1,2].set_yticks([])
            axs[int(t/plot_every)+1,3].set_yticks([])
            for i in range(len(patterns)):
                axs[int(t/plot_every)+1,2].bar(colors, predator_counts2[:,i], label = colors, color = colors, hatch = patterns[i],bottom = predator_bottoms2[:,i],edgecolor='black')
                axs[int(t/plot_every)+1,3].bar(colors, model_counts2[:,i], color = colors,  hatch = patterns[i],bottom = model_bottoms2[:,i],edgecolor='black')

            m_predator_counts = count(m_predator_list, pat)
            m_predator_bottoms = bottoms(m_predator_counts, pat)
            axs[int(t/plot_every)+1,4].set_yticks([])
            for i in range(len(patterns)):
                axs[int(t/plot_every)+1,4].bar(colors, m_predator_counts[:,i], label = colors, color = colors, hatch = patterns[i],bottom = m_predator_bottoms[:,i],edgecolor='black')
        
    plt.show()

#_______________________________________


def run_simulations(fixed_param1, fixed_value1, fixed_param2, fixed_value2, param_to_vary, param_values):
    """
    Runs the simulation with two fixed parameters and one varying parameter.

    Args:
        fixed_param1 (str): The name of the first fixed parameter ("discrim", "migration_rate", "cost_of_encounter").
        fixed_value1 (float): The value for the first fixed parameter.
        fixed_param2 (str): The name of the second fixed parameter ("discrim", "migration_rate", "cost_of_encounter").
        fixed_value2 (float): The value for the second fixed parameter.
        param_to_vary (str): The name of the parameter to vary ("discrim", "migration_rate", "cost_of_encounter").
        param_values (list): A list of values for the parameter to vary.
    """

    # Default total number of predators per community
    total_predators_per_community = 1000

    # Loop over the values of the varying parameter
    for value in param_values:
        # Set the values for each parameter
        if param_to_vary == "discrim":
            discrim = value
            migration_rate = fixed_value1 if fixed_param1 == "migration_rate" else fixed_value2
            cost_of_encounter = fixed_value1 if fixed_param1 == "cost_of_encounter" else fixed_value2
        elif param_to_vary == "migration_rate":
            discrim = fixed_value1 if fixed_param1 == "discrim" else fixed_value2
            migration_rate = value
            cost_of_encounter = fixed_value1 if fixed_param1 == "cost_of_encounter" else fixed_value2
        elif param_to_vary == "cost_of_encounter":
            discrim = fixed_value1 if fixed_param1 == "discrim" else fixed_value2
            migration_rate = fixed_value1 if fixed_param1 == "migration_rate" else fixed_value2
            cost_of_encounter = value
        else:
            raise ValueError("Invalid parameter to vary. Must be one of 'discrim', 'migration_rate', or 'cost_of_encounter'.")

        # Calculate the number of local and migratory predators based on migration rate
        n_l_predators = int(total_predators_per_community * (1 - migration_rate))  # Local predators
        n_m_predators1 = int(total_predators_per_community * migration_rate)  # Migratory predators for community 1
        n_m_predators2 = n_m_predators1  # Migratory predators for community 2

        # Create a dynamic file name based on the varying parameter and values
        file_name = f"Pat_mig_{migration_rate}_disc_{discrim}_EF_{cost_of_encounter}_100t_Mut_rate_0.01"

        # Call the export_to_csv function with the calculated parameters
        export_to_csv(file_name=file_name,
                      trials=1000,
                      n_l_predators=n_l_predators,
                      n_models=1000,
                      mut=0.01,
                      t_before_1=1500,
                      t_before_2=1500,
                      t_max=8000,
                      n_m_predators1=n_m_predators1,
                      n_m_predators2=n_m_predators2,
                      discrim=discrim,
                      pat=True,
                      interactions=1000,
                      cost_of_encounter=cost_of_encounter)

        # Print out the status
        print(f"Simulation completed with {param_to_vary} {value} and exported to: {file_name}")

#Parameters set above: trials = number of trials; n_l_predators = number of local predators in each community;
#n_models = number of prey individuals in each community; mut = mutation rate;
#t_before_1 = number of generations before community 1 experiences migratory predators;
#t_before_2 = number of generations before community 2 experiences migratory predators; t_max = maximum number of generations per trial;
#n_m_predators = number of migratory predators; discrim = discrimination aptitude;
#pat = inclusion of patterns in the simulation (True/False); interactions = number of interactions between predators and prey per generation;
#cost_of_encounter = cost of encounter.
#Scenarios run below: in each scenario two parameters are fixed and one parameter is varied according
#to the values set.

def run_multiple_simulation_scenarios():
    """
    Automates running multiple simulation scenarios with different fixed and varying parameters.
    """

    # Define scenarios with different fixed and varying parameters

##  # Scenario 1: Vary discrim, fix migration_rate and cost_of_encounter
    run_simulations(fixed_param1="migration_rate", fixed_value1=0.4,
                    fixed_param2="cost_of_encounter", fixed_value2=0.5,
                    param_to_vary="discrim", param_values=[0.1,0.2,0.3,0.4,0.5, 0.6, 0.7, 0.8, 0.9])
    

    # Scenario 2: Vary migration_rate, fix discrim and cost_of_encounter
    run_simulations(fixed_param1="discrim", fixed_value1=0.8,
                    fixed_param2="cost_of_encounter", fixed_value2=0.5,
                    param_to_vary="migration_rate", param_values=[0, 0.05, 0.1, 0.15,0.25,0.3,0.35,0.4,0.45,0.5])

    # Scenario 3: Vary cost_of_encounter, fix discrim and migration_rate
    run_simulations(fixed_param1="discrim", fixed_value1=0.8,
                    fixed_param2="migration_rate", fixed_value2=0.4,
                    param_to_vary="cost_of_encounter", param_values=[0.3,0.4, 0.5, 0.6, 0.7, 0.8,0.9,1])

#To call the master function to run all scenarios sequentially:
#run_multiple_simulation_scenarios()
